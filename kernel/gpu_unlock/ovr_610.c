// SPDX-License-Identifier: GPL-2.0-only
/*
 * Ada Lovelace (AD10x) RECONF TPC/SM unlock via 3-phase GPC_OVR sandwich.
 *
 * On Ada, effective per-GPC TPC disable status follows:
 *   STATUS_OPT_TPC_GPC[g] = OPT_DISABLE[g] | (RECONF[g] & ~GPC_OVR[g]) | CTRL[g]
 *
 * Stage 1 opens RECONFIG_PLM (0x008200d8 = 0xffffffff), which survives PCIe FLR.
 * Because signed SEC2 AHESASC rejects GPC_OVR != 0 with SEC2_MBOX0 = 0x9f while
 * locking WPR1, we cannot leave GPC_OVR set continuously across GSP-RM boot:
 *   Phase 1 (arm before nvidia probe): set GPC_OVR = mask so OBJGRMGR sees extra SMs.
 *   Phase 2 (T_gsp + drop_ms):         drop GPC_OVR = 0 right before AHESASC runs.
 *   Phase 3 (WPR1_lock + restore_ms):  restore GPC_OVR = mask before OBJGR loads FECS/GPCCS.
 */
#include <linux/delay.h>
#include <linux/io.h>
#include <linux/kernel.h>
#include <linux/kthread.h>
#include <linux/pci.h>
#include <linux/sched.h>
#include <linux/sched/task.h>
#include <linux/timekeeping.h>

#include "ovr_610.h"
#include "registers.h"

struct ada_die_layout {
	u32 chip;
	const char *name;
	u8 num_gpcs;
	u8 widths[GU_ADA_MAX_GPCS];
};

static const struct ada_die_layout ada_dies[] = {
	{ 0x192, "AD102", 12, { 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6 } },
	{ 0x193, "AD103",  7, { 6, 6, 6, 4, 6, 6, 6 } },
	{ 0x194, "AD104",  5, { 6, 6, 6, 6, 6 } },
	{ 0x196, "AD106",  3, { 6, 6, 6 } },
	{ 0x197, "AD107",  3, { 4, 4, 4 } },
};

static const u32 ada_tpc_defective[GU_ADA_MAX_GPCS] = {
	0x008205c8u, 0x00820508u, 0x0082050cu, 0x00820514u,
	0x00820564u, 0x008205acu, 0x00820b84u, 0x008210a0u,
	0x008210a4u, 0x008210a8u, 0x008210acu, 0x008210b0u,
};

static const u32 ada_tpc_disable_cp[GU_ADA_MAX_GPCS] = {
	0x00820230u, 0x00820504u, 0x008205f4u, 0x008205a0u,
	0x008204c4u, 0x008204ccu, 0x00820b8cu, 0x00821260u,
	0x00821264u, 0x00821268u, 0x0082126cu, 0x00821270u,
};

static const u32 ada_tpc_reconfig[GU_ADA_MAX_GPCS] = {
	0x00820788u, 0x0082078cu, 0x00820790u, 0x00820794u,
	0x00820798u, 0x0082079cu, 0x00820b94u, 0x00821218u,
	0x0082121cu, 0x00821238u, 0x0082123cu, 0x0082125cu,
};

static const u32 ada_tpc_disable[GU_ADA_MAX_GPCS] = {
	0x00820760u, 0x00820764u, 0x00820768u, 0x0082076cu,
	0x00820770u, 0x00820774u, 0x00820778u, 0x0082077cu,
	0x00820780u, 0x00820784u, 0x00820ba0u, 0x00820ba4u,
};

static const struct ada_die_layout *find_ada_die(u32 chip)
{
	size_t i;

	for (i = 0; i < ARRAY_SIZE(ada_dies); i++)
		if (ada_dies[i].chip == chip)
			return &ada_dies[i];
	return NULL;
}

bool gu_ovr_is_ada(u32 chip)
{
	return find_ada_die(chip) != NULL;
}

static bool word_readable(u32 v)
{
	return v != ~0u && (v & 0xffff0000u) != 0xbadf0000u;
}

static u32 ovr_status_formula(u32 opt, u32 reconf, u32 ovr, u32 ctrl)
{
	return opt | (reconf & ~ovr) | ctrl;
}

static bool tgsp_word_seen(u32 v)
{
	if (v == GU_OVR_SYNC_TGSP_VALUE)
		return true;
	return word_readable(v) && !(v & GU_OVR_SYNC_LOCK_MASK) &&
	       ((v & 0x0f00u) == 0x0800u || (v & 0x0f00u) == 0x0f00u);
}

static bool tgsp_pair_seen(u32 rd, u32 wr)
{
	/* Ada sets WRITE=0x08000800 early during booter_load while READ is still
	 * 0x08000e00 (~105 ms before real T_gsp). Require both to match. */
	return tgsp_word_seen(rd) && tgsp_word_seen(wr);
}

static bool wpr1_lock_seen(u32 rd, u32 wr)
{
	const u32 need = GU_OVR_SYNC_TGSP_VALUE | GU_OVR_SYNC_LOCK_MASK;

	return (word_readable(rd) && (rd & need) == need) ||
	       (word_readable(wr) && (wr & need) == need);
}

void gu_ovr_log_tpc_scan(struct pci_dev *pdev, u32 chip, void __iomem *bar)
{
	const struct ada_die_layout *die = find_ada_die(chip);
	u32 plm, stat_gpc;
	unsigned int full_tpcs = 0, active_tpcs = 0;
	unsigned int opt_cut = 0, rec_cut = 0, def_cut = 0, usable_rec = 0;
	u8 g, t;

	if (!die || !bar)
		return;
	plm = readl(bar + GU_RECONFIG_PLM_OFFSET);
	stat_gpc = readl(bar + GU_FUSE_STATUS_OPT_GPC_OFFSET);
	if (!word_readable(stat_gpc)) {
		pci_warn(pdev, "gpu_unlock: Ada TPC scan skipped (STATUS_OPT_GPC=%#x unreadable)\n",
			 stat_gpc);
		return;
	}

	for (g = 0; g < die->num_gpcs; g++) {
		u32 wmask = (1u << die->widths[g]) - 1u;
		u32 status = readl(bar + GU_FUSE_STATUS_OPT_TPC_GPC(g));
		u32 opt = readl(bar + ada_tpc_disable[g]);
		u32 reconf = readl(bar + ada_tpc_reconfig[g]);
		u32 ctrl = readl(bar + GU_FUSE_CTRL_OPT_TPC_GPC(g));
		u32 ovr = readl(bar + GU_FUSE_GPC_SM_OVR(g));
		u32 def = readl(bar + ada_tpc_defective[g]);
		u32 cp = readl(bar + ada_tpc_disable_cp[g]);
		bool gpc_off = (stat_gpc >> g) & 1u;
		u32 gpc_usable = 0;

		full_tpcs += die->widths[g];
		if (!word_readable(status) || !word_readable(opt) ||
		    !word_readable(reconf) || !word_readable(def) || !word_readable(cp))
			continue;

		for (t = 0; t < die->widths[g]; t++) {
			u32 bit = 1u << t;

			if (gpc_off || (status & bit)) {
				if ((def | cp) & bit)
					def_cut++;
				else if (!gpc_off && !(opt & bit) && !(ctrl & bit) && (reconf & bit)) {
					rec_cut++;
					usable_rec++;
					gpc_usable |= bit;
				} else
					opt_cut++;
			} else {
				active_tpcs++;
			}
		}

		if (gpc_off || (status & wmask) || (reconf & wmask) || ((def | cp) & wmask)) {
			pci_info(pdev,
				 "gpu_unlock: tpc-scan GPC%u width=%u gpc_off=%u status=%#x opt=%#x reconf=%#x ctrl=%#x ovr=%#x def=%#x cp=%#x usable_rec_mask=%#x\n",
				 g, die->widths[g], gpc_off, status & wmask, opt & wmask,
				 reconf & wmask, ctrl & wmask, ovr & wmask,
				 def & wmask, cp & wmask, gpc_usable);
		}
	}

	pci_info(pdev,
		 "gpu_unlock: tpc-scan die=%s active=%u/%u TPC (%u/%u SM) cuts: opt=%u reconf=%u def=%u -> unlockable=%u TPC (+%u SM) reconfig_plm=%#x\n",
		 die->name, active_tpcs, full_tpcs, active_tpcs * 2, full_tpcs * 2,
		 opt_cut, rec_cut, def_cut, usable_rec, usable_rec * 2, plm);
}

static size_t build_ada_plans(struct gu_ovr *ovr, const struct ada_die_layout *die)
{
	u32 stat_gpc = readl(ovr->bar + GU_FUSE_STATUS_OPT_GPC_OFFSET);
	size_t count = 0;
	u8 g;

	if (!word_readable(stat_gpc))
		return 0;

	for (g = 0; g < die->num_gpcs; g++) {
		u32 wmask = (1u << die->widths[g]) - 1u;
		u32 status, opt, reconf, ctrl, cur_ovr, def, cp;
		u32 protected_bits, fused_bits, usable, expected_orig;
		struct gu_ovr_plan *p;

		if (!((ovr->cfg.gpc_mask >> g) & 1u))
			continue;
		if ((stat_gpc >> g) & 1u)
			continue;

		status = readl(ovr->bar + GU_FUSE_STATUS_OPT_TPC_GPC(g));
		opt = readl(ovr->bar + ada_tpc_disable[g]);
		reconf = readl(ovr->bar + ada_tpc_reconfig[g]);
		ctrl = readl(ovr->bar + GU_FUSE_CTRL_OPT_TPC_GPC(g));
		cur_ovr = readl(ovr->bar + GU_FUSE_GPC_SM_OVR(g));
		def = readl(ovr->bar + ada_tpc_defective[g]);
		cp = readl(ovr->bar + ada_tpc_disable_cp[g]);

		if (!word_readable(status) || !word_readable(opt) ||
		    !word_readable(reconf) || !word_readable(ctrl) ||
		    !word_readable(cur_ovr) || !word_readable(def) ||
		    !word_readable(cp))
			continue;
		if (!reconf || (reconf & ~0x3fu))
			continue;

		protected_bits = (def | cp) & 0x3fu;
		fused_bits = (opt | ctrl) & 0x3fu;
		usable = (reconf & wmask) & ~protected_bits & ~fused_bits;
		if (!usable)
			continue;

		expected_orig = ovr_status_formula(opt, reconf, cur_ovr, ctrl);
		if ((status & usable) != (expected_orig & usable)) {
			pci_warn(ovr->pdev,
				 "gpu_unlock: ovr-race skipping GPC%u: status=%#x != formula=%#x on mask=%#x\n",
				 g, status, expected_orig, usable);
			continue;
		}

		p = &ovr->plans[count++];
		p->gpc = g;
		p->mask = usable;
		p->ovr_orig = cur_ovr & ~usable;
		p->drop_ovr = cur_ovr & ~usable;
		p->target_ovr = cur_ovr | usable;
		p->status_drop = ovr_status_formula(opt, reconf, p->drop_ovr, ctrl);
		p->status_target = ovr_status_formula(opt, reconf, p->target_ovr, ctrl);
	}
	return count;
}

static int write_plans_phase(struct gu_ovr *ovr, bool target)
{
	u32 boot0 = readl(ovr->bar + GU_PMC_BOOT_0_OFFSET);
	size_t i;

	if (boot0 != ovr->boot0) {
		pci_err(ovr->pdev, "gpu_unlock: ovr-race BAR0 changed before %s write (boot0=%#x expected=%#x)\n",
			target ? "target" : "drop", boot0, ovr->boot0);
		return -ENODEV;
	}
	for (i = 0; i < ovr->plan_count; i++) {
		const struct gu_ovr_plan *p = &ovr->plans[i];
		u32 ovr_addr = GU_FUSE_GPC_SM_OVR(p->gpc);
		u32 st_addr = GU_FUSE_STATUS_OPT_TPC_GPC(p->gpc);
		u32 val = target ? p->target_ovr : p->drop_ovr;
		u32 exp_st = target ? p->status_target : p->status_drop;
		u32 rb_ovr, rb_st;

		writel(val, ovr->bar + ovr_addr);
		rb_ovr = readl(ovr->bar + ovr_addr);
		rb_st = readl(ovr->bar + st_addr);
		if (rb_ovr != val || (rb_st & p->mask) != (exp_st & p->mask)) {
			pci_err(ovr->pdev,
				"gpu_unlock: ovr-race GPC%u %s write=%#x mismatch (ovr_rb=%#x status_rb=%#x expected_status=%#x mask=%#x)\n",
				p->gpc, target ? "target" : "drop", val, rb_ovr,
				rb_st, exp_st, p->mask);
			return -EIO;
		}
	}
	return 0;
}

static void restore_orig_ovrs(struct gu_ovr *ovr)
{
	size_t i;

	if (!ovr->bar || readl(ovr->bar + GU_PMC_BOOT_0_OFFSET) != ovr->boot0)
		return;
	for (i = 0; i < ovr->plan_count; i++) {
		const struct gu_ovr_plan *p = &ovr->plans[i];

		writel(p->ovr_orig, ovr->bar + GU_FUSE_GPC_SM_OVR(p->gpc));
		(void)readl(ovr->bar + GU_FUSE_GPC_SM_OVR(p->gpc));
	}
}

static bool ovr_cancelled(struct gu_ovr *ovr)
{
	return kthread_should_stop() || atomic_read(&ovr->cancel);
}

/* Sleep until 1.5 ms before target_kt while watching for early WPR1 lock,
 * then tight-spin the final 1.5 ms for microsecond write accuracy. */
static int wait_until_precise(struct gu_ovr *ovr, ktime_t target_kt, bool check_early_lock)
{
	for (;;) {
		ktime_t now = ktime_get();
		s64 rem_us = ktime_us_delta(target_kt, now);

		if (ovr_cancelled(ovr))
			return -ECANCELED;
		if (check_early_lock) {
			u32 rd = readl(ovr->bar + GU_WPR_ALLOW_READ_OFFSET);
			u32 wr = readl(ovr->bar + GU_WPR_ALLOW_WRITE_OFFSET);

			if (wpr1_lock_seen(rd, wr)) {
				pci_err(ovr->pdev,
					"gpu_unlock: ovr-race WPR1 locked early before Phase 2 drop (rem=%lld us rd=%#x wr=%#x)\n",
					(long long)rem_us, rd, wr);
				return -ETIME;
			}
		}
		if (rem_us <= 0)
			return 0;
		if (rem_us > 1500)
			usleep_range(250, min_t(s64, rem_us - 1200, 500));
		else
			break;
	}
	while (ktime_compare(ktime_get(), target_kt) < 0) {
		if (ovr_cancelled(ovr))
			return -ECANCELED;
		cpu_relax();
	}
	return 0;
}

static int gu_ovr_thread(void *data)
{
	struct gu_ovr *ovr = data;
	ktime_t t0, deadline, t_gsp, drop_at, t_lock, restore_at, t_done;
	bool start_matched, saw_nonmatch, ok = false;
	u32 rd = ovr->sync_rd0, wr = ovr->sync_wr0;
	int ret = 0;

	sched_set_fifo(current);
	t0 = ktime_get();
	deadline = ktime_add_ms(t0, ovr->cfg.timeout_ms);
	start_matched = tgsp_pair_seen(ovr->sync_rd0, ovr->sync_wr0);
	saw_nonmatch = !start_matched;
	complete(&ovr->ready);

	/* Step 1: Wait for T_gsp (READ=0x08000800 && WRITE=0x08000800). */
	for (;;) {
		bool matched;

		if (ovr_cancelled(ovr)) {
			ret = -ECANCELED;
			goto out;
		}
		rd = readl(ovr->bar + GU_WPR_ALLOW_READ_OFFSET);
		wr = readl(ovr->bar + GU_WPR_ALLOW_WRITE_OFFSET);
		matched = tgsp_pair_seen(rd, wr);
		if (matched && (!start_matched || saw_nonmatch)) {
			t_gsp = ktime_get();
			break;
		}
		if (!matched)
			saw_nonmatch = true;
		if (ktime_compare(ktime_get(), deadline) >= 0) {
			pci_err(ovr->pdev,
				"gpu_unlock: ovr-race timeout waiting for T_gsp (%u ms; last rd=%#x wr=%#x)\n",
				ovr->cfg.timeout_ms, rd, wr);
			ret = -ETIMEDOUT;
			goto out;
		}
		usleep_range(200, 300);
	}

	/* Step 2: Wait T_gsp + drop_ms, then drop GPC_OVR = 0 for SEC2 AHESASC. */
	drop_at = ktime_add_ms(t_gsp, ovr->cfg.drop_ms);
	ret = wait_until_precise(ovr, drop_at, true);
	if (ret)
		goto out;
	ret = write_plans_phase(ovr, false);
	if (ret)
		goto out;
	drop_at = ktime_get();

	/* Step 3: Poll for WPR1 lock (0x08000880). */
	for (;;) {
		if (ovr_cancelled(ovr)) {
			ret = -ECANCELED;
			goto out;
		}
		rd = readl(ovr->bar + GU_WPR_ALLOW_READ_OFFSET);
		wr = readl(ovr->bar + GU_WPR_ALLOW_WRITE_OFFSET);
		if (wpr1_lock_seen(rd, wr)) {
			t_lock = ktime_get();
			break;
		}
		if (ktime_compare(ktime_get(), deadline) >= 0) {
			pci_err(ovr->pdev,
				"gpu_unlock: ovr-race timeout waiting for WPR1 lock (%u ms; last rd=%#x wr=%#x)\n",
				ovr->cfg.timeout_ms, rd, wr);
			ret = -ETIMEDOUT;
			goto out;
		}
		usleep_range(100, 200);
	}

	/* Step 4: Wait WPR1_lock + restore_ms, then restore GPC_OVR = target_ovr. */
	restore_at = ktime_add_ms(t_lock, ovr->cfg.restore_ms);
	ret = wait_until_precise(ovr, restore_at, false);
	if (ret)
		goto out;
	ret = write_plans_phase(ovr, true);
	if (ret)
		goto out;
	t_done = ktime_get();
	ok = true;

	pci_info(ovr->pdev,
		 "gpu_unlock: ovr-race RESULT=RACE-OK plans=%zu tgsp=+%lldus drop=+%lldus(tgsp+%lldus) lock=+%lldus(margin=%lldus) restore=+%lldus wpr1_lo=%#x->%#x\n",
		 ovr->plan_count,
		 (long long)ktime_us_delta(t_gsp, t0),
		 (long long)ktime_us_delta(drop_at, t0),
		 (long long)ktime_us_delta(drop_at, t_gsp),
		 (long long)ktime_us_delta(t_lock, t0),
		 (long long)ktime_us_delta(t_lock, drop_at),
		 (long long)ktime_us_delta(t_done, t0),
		 ovr->wpr1_lo0,
		 readl(ovr->bar + GU_WPR1_ADDR_LO_OFFSET));

out:
	if (!ok) {
		restore_orig_ovrs(ovr);
		if (ret != -ECANCELED)
			pci_err(ovr->pdev, "gpu_unlock: ovr-race failed (%d), restored stock GPC_OVR\n",
				ret);
	}
	if (ovr->bar) {
		pci_iounmap(ovr->pdev, ovr->bar);
		ovr->bar = NULL;
	}
	return 0;
}

void gu_ovr_init(struct gu_ovr *ovr, struct pci_dev *pdev, u32 chip)
{
	memset(ovr, 0, sizeof(*ovr));
	ovr->pdev = pdev;
	ovr->chip = chip;
	mutex_init(&ovr->lock);
	init_completion(&ovr->ready);
	atomic_set(&ovr->cancel, 0);
}

static void gu_ovr_stop_locked(struct gu_ovr *ovr)
{
	struct task_struct *task = ovr->task;

	if (!task)
		return;
	ovr->task = NULL;
	atomic_set(&ovr->cancel, 1);
	kthread_stop(task);
	put_task_struct(task);
}

void gu_ovr_stop(struct gu_ovr *ovr)
{
	if (!ovr->pdev)
		return;
	mutex_lock(&ovr->lock);
	gu_ovr_stop_locked(ovr);
	mutex_unlock(&ovr->lock);
}

int gu_ovr_arm_and_start(struct gu_ovr *ovr, const struct gu_ovr_cfg *cfg)
{
	const struct ada_die_layout *die = find_ada_die(ovr->chip);
	struct pci_dev *pdev = ovr->pdev;
	struct task_struct *task;
	u16 cmd = 0;
	u32 plm;
	size_t i;
	int ret = 0;

	if (!die || !pdev || !cfg)
		return 0;

	mutex_lock(&ovr->lock);
	gu_ovr_stop_locked(ovr);

	ovr->cfg = *cfg;
	ovr->plan_count = 0;
	ovr->restored_mem_cmd = false;
	atomic_set(&ovr->cancel, 0);
	reinit_completion(&ovr->ready);

	if (pci_read_config_word(pdev, PCI_COMMAND, &cmd) || cmd == 0xffff) {
		ret = -ENODEV;
		goto out_unlock;
	}
	if (!(cmd & PCI_COMMAND_MEMORY)) {
		if (pci_write_config_word(pdev, PCI_COMMAND, cmd | PCI_COMMAND_MEMORY)) {
			ret = -EIO;
			goto out_unlock;
		}
		ovr->saved_cmd = cmd;
		ovr->restored_mem_cmd = true;
	}

	/* Map BAR0 without pci_request_region() or devres so nvidia's probe
	 * claims BAR0 cleanly while our kthread watches WPR1 sync registers. */
	ovr->bar = pci_iomap(pdev, 0, 0);
	if (!ovr->bar) {
		ret = -ENOMEM;
		goto out_cmd;
	}

	ovr->boot0 = readl(ovr->bar + GU_PMC_BOOT_0_OFFSET);
	if (!ovr->boot0 || !word_readable(ovr->boot0) ||
	    ((ovr->boot0 >> 20) & 0x1ffu) != ovr->chip) {
		pci_err(pdev, "gpu_unlock: ovr-race invalid PMC_BOOT_0=%#x\n", ovr->boot0);
		ret = -ENODEV;
		goto out_unmap;
	}

	plm = readl(ovr->bar + GU_RECONFIG_PLM_OFFSET);
	if (plm != 0xffffffffu) {
		pci_warn(pdev, "gpu_unlock: ovr-race skipped (RECONFIG_PLM=%#x is not open)\n", plm);
		goto out_unmap;
	}

	ovr->plan_count = build_ada_plans(ovr, die);
	if (!ovr->plan_count) {
		pci_info(pdev, "gpu_unlock: ovr-race skipped (no unmarked RECONF-cut TPCs on %s)\n",
			 die->name);
		goto out_unmap;
	}

	/* Phase 1: Arm GPC_OVR before nvidia probes / resumes GSP-RM. */
	ret = write_plans_phase(ovr, true);
	if (ret) {
		restore_orig_ovrs(ovr);
		goto out_unmap;
	}

	for (i = 0; i < ovr->plan_count; i++) {
		const struct gu_ovr_plan *p = &ovr->plans[i];

		pci_info(pdev,
			 "gpu_unlock: ovr-race Phase 1 armed GPC%u mask=%#x ovr=%#x->%#x status=%#x->%#x\n",
			 p->gpc, p->mask, p->ovr_orig, p->target_ovr,
			 p->status_drop, p->status_target);
	}

	ovr->sync_rd0 = readl(ovr->bar + GU_WPR_ALLOW_READ_OFFSET);
	ovr->sync_wr0 = readl(ovr->bar + GU_WPR_ALLOW_WRITE_OFFSET);
	ovr->wpr1_lo0 = readl(ovr->bar + GU_WPR1_ADDR_LO_OFFSET);

	/* Ownership of ovr->bar transfers to gu_ovr_thread on wake_up_process(). */
	task = kthread_create(gu_ovr_thread, ovr, "gu_ovr_%s", pci_name(pdev));
	if (IS_ERR(task)) {
		ret = PTR_ERR(task);
		pci_err(pdev, "gpu_unlock: ovr-race kthread_create failed (%d)\n", ret);
		restore_orig_ovrs(ovr);
		goto out_unmap;
	}
	get_task_struct(task);
	ovr->task = task;
	wake_up_process(task);
	wait_for_completion(&ovr->ready);
	mutex_unlock(&ovr->lock);
	return 0;

out_unmap:
	if (ovr->bar) {
		pci_iounmap(pdev, ovr->bar);
		ovr->bar = NULL;
	}
out_cmd:
	if (ovr->restored_mem_cmd)
		pci_write_config_word(pdev, PCI_COMMAND, ovr->saved_cmd);
out_unlock:
	mutex_unlock(&ovr->lock);
	return ret;
}
