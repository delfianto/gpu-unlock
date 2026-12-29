/* SPDX-License-Identifier: GPL-2.0-only */
#ifndef GPU_UNLOCK_OVR_610_H
#define GPU_UNLOCK_OVR_610_H

#include <linux/atomic.h>
#include <linux/completion.h>
#include <linux/mutex.h>
#include <linux/types.h>

struct pci_dev;
struct task_struct;

#define GU_ADA_MAX_GPCS 12

struct gu_ovr_plan {
	u8 gpc;
	u32 mask;
	u32 ovr_orig;
	u32 drop_ovr;
	u32 target_ovr;
	u32 status_drop;
	u32 status_target;
};

struct gu_ovr_cfg {
	unsigned int drop_ms;
	unsigned int restore_ms;
	unsigned int timeout_ms;
	unsigned int gpc_mask;
};

struct gu_ovr {
	struct pci_dev *pdev;
	u32 chip;
	struct mutex lock;
	struct task_struct *task;
	struct completion ready;
	atomic_t cancel;
	void __iomem *bar;
	bool restored_mem_cmd;
	u16 saved_cmd;
	u32 boot0;
	u32 sync_rd0;
	u32 sync_wr0;
	u32 wpr1_lo0;
	struct gu_ovr_cfg cfg;
	struct gu_ovr_plan plans[GU_ADA_MAX_GPCS];
	size_t plan_count;
};

bool gu_ovr_is_ada(u32 chip);
void gu_ovr_log_tpc_scan(struct pci_dev *pdev, u32 chip, void __iomem *bar);

void gu_ovr_init(struct gu_ovr *ovr, struct pci_dev *pdev, u32 chip);
int gu_ovr_arm_and_start(struct gu_ovr *ovr, const struct gu_ovr_cfg *cfg);
void gu_ovr_stop(struct gu_ovr *ovr);

#endif
