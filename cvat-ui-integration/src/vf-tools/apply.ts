// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// Writes proposed boxes into the job as ONE undo step ('Applied tool'), keeping object IDs. Uses
// job.actions.transaction from vf-tools.patch (cvat-core). Nothing is saved to the server: the person
// still decides when to save.

import { Job, ObjectState } from 'cvat-core-wrapper';
import { fetchAnnotationsAsync } from 'actions/annotation-actions';
import { getCVATStore } from 'cvat-store';
import { ToolProposal } from './api';

export interface SkippedProposal {
    proposal: ToolProposal;
    reason: string;
}

export interface ApplyResult {
    applied: number;
    frames: number;
    skipped: SkippedProposal[];
}

async function stateAt(job: Job, frame: number, clientID: number): Promise<ObjectState | null> {
    const states: ObjectState[] = await job.annotations.get(frame, false, []);
    return states.find((state) => state.clientID === clientID) ?? null;
}

export async function applyProposals(job: Job, proposals: ToolProposal[]): Promise<ApplyResult> {
    // Proposals are absolute boxes computed from the state before the tool ran. Each save makes a
    // keyframe, which changes the interpolated boxes of later frames, so nothing is read back between
    // writes: targets are checked first, then written.
    const targets: { proposal: ToolProposal }[] = [];
    const skipped: SkippedProposal[] = [];
    for (const proposal of proposals) {
        const state = await stateAt(job, proposal.frame, proposal.client_id);
        if (!state) {
            skipped.push({ proposal, reason: 'object not on this frame any more' });
        } else if (state.outside) {
            skipped.push({ proposal, reason: 'object is outside on this frame' });
        } else if (state.lock) {
            skipped.push({ proposal, reason: 'object is locked' });
        } else if (proposal.points.length < 9 || !proposal.points.every((v) => Number.isFinite(v))) {
            skipped.push({ proposal, reason: 'invalid box' });
        } else {
            targets.push({ proposal });
        }
    }

    if (targets.length) {
        await job.actions.transaction(async () => {
            for (const { proposal } of targets) {
                const state = await stateAt(job, proposal.frame, proposal.client_id);
                if (!state) throw new Error(`Object #${proposal.client_id} disappeared from frame ${proposal.frame}`);
                state.points = proposal.points;
                await state.save();
            }
        });
        // Refresh the object list and the undo history shown by the UI (Ctrl+Z, toolbar).
        await getCVATStore().dispatch(fetchAnnotationsAsync() as any);
    }

    return {
        applied: targets.length,
        frames: new Set(targets.map(({ proposal }) => proposal.frame)).size,
        skipped,
    };
}
