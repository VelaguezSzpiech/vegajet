# VJ_VA_SLIDE: another start address in every process (off by default; b9811fad)
Fits the evidence, does not prove the cause. Source read: mainline Linux v7.0 (not Ubuntu's patched copy), scheduler = firmware (`sched_policy` 0).
1. Six faults, 25 Dec (02:09, 04:05, 04:30, 05:57, 11:10, 11:50), all card 0, VMID 8, read by the command processor (CPF/CPC, UTCL2) on the queue pointer page, before any kernel; the page was mapped (queue creation refuses unmapped pointer pages: `kfd_queue_buffer_get`).
2. The firmware picks the VMID: `set_sched_resources` only hands it a mask; `pm_map_process_v9` carries the page table base and no flush request.
3. `kfd_flush_tlb` by VMID assignment (`allocate_vmid`, `deallocate_vmid`) exists only WITHOUT the firmware scheduler. `process_termination_cpsch` and `amdgpu_vm_fini` flush nothing.
4. After mapping memory the driver flushes by PASID (`PACKET3_INVALIDATE_TLBS`). Our inference: before the first queue runs no VMID carries the new PASID, so this cannot remove entries of VMID 8 left by the old process. It is also skipped when `tlb_seq` has not changed.
5. The pointer page is read through the queue's own VMID (the fault reports say vmid 8, UTCL2), so it does go through that cache.
Open: whether the closed scheduler firmware flushes a VMID when it hands it on. The driver source cannot answer that; so the cause stays "likely".
Why the slide would help: all programs start at 0x1000000000. A step of 512 GB is one entry of the top page directory, so no cached level of the old process fits (1 in 127 repeats the step).
Test A, exactness: PASS, cards/slide2.log (25 Dec 12:0x), start 0x199000000000, two arms, two rounds, address check in round 0: window, compressed state, routes, picks, last logits (fnv 38630e7cc218c618, the same as last28 at the usual address) and 16 one-row steps identical. The test program slid; a shared loader (vj_holder) needs the switch too.
Pause: 3 s do not prevent it. 11:50: job before ended 11:50:33, next one started 11:50:33 with 3 s wait, fault 11:50:36; 11:10: 11:10:03 and 11:10:07. Since 11:52 the coordinator waits 10 s.
Test B, effect: count only, during normal runs. DeepSeek: 2 faults in 113 starts before the pause, 1 in about 50 with 3 s. About 170 clean starts are needed for 95 %.
Do not provoke the fault by removing the pause: a fault can cost a card. Proposal: keep the pause, add the slide after test A, in the Hy4.1 programs too.
