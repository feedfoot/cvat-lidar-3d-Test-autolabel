// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// Runs a sidecar tool on the boxes the UI shows (unsaved edits included) and turns the answer into
// preview rows.

import {
    Job, ObjectState, ObjectType, ShapeType,
} from 'cvat-core-wrapper';
import { getCVATStore } from 'cvat-store';
import { ToolBox, runTool } from './api';
import { PreviewData, PreviewRow } from './preview-dialog';
import { VfTool } from './tools';

function toToolBox(state: ObjectState, frame: number): ToolBox {
    return {
        client_id: state.clientID as number,
        label: state.label?.name ?? '',
        frame,
        points: (state.points as number[]).slice(0, 16),
        server_id: state.serverID ?? null,
    };
}

function isVisibleCuboid(state: ObjectState | undefined): state is ObjectState {
    return Boolean(state && state.shapeType === ShapeType.CUBOID && !state.outside);
}

async function collectBoxes(job: Job, tool: VfTool, clientID: number, frame: number): Promise<ToolBox[]> {
    const onFrame: ObjectState[] = await job.annotations.get(frame, false, []);
    const selected = onFrame.find((state) => state.clientID === clientID);
    if (!isVisibleCuboid(selected)) {
        throw new Error(`Object #${clientID} is not a visible cuboid on frame ${frame}.`);
    }
    if (tool.scope === 'frame') {
        return onFrame.filter(isVisibleCuboid).map((state) => toToolBox(state, frame));
    }
    if (tool.scope === 'box' || selected.objectType !== ObjectType.TRACK) {
        return [toToolBox(selected, frame)];
    }
    // The track on every frame where it is visible, interpolated frames included.
    const boxes: ToolBox[] = [];
    for (let f = job.startFrame; f <= job.stopFrame; f++) {
        const states: ObjectState[] = f === frame ? onFrame : await job.annotations.get(f, false, []);
        const state = states.find((s) => s.clientID === clientID);
        if (isVisibleCuboid(state)) boxes.push(toToolBox(state, f));
    }
    return boxes;
}

export async function runSidecarTool(tool: VfTool, clientID: number): Promise<PreviewData> {
    const state = getCVATStore().getState();
    const job: Job | null = state.annotation.job.instance;
    if (!job) throw new Error('No job is open.');
    const frame: number = state.annotation.player.frame.number;

    const boxes = await collectBoxes(job, tool, clientID, frame);
    const response = await runTool(tool.id, {
        job_id: job.id,
        frame,
        boxes,
        options: tool.options ?? {},
    });

    const labels = new Map(boxes.map((box) => [box.client_id, box.label]));
    const proposals = new Map(response.proposals.map((p) => [`${p.client_id}:${p.frame}`, p]));
    const rows = new Map<string, PreviewRow>();
    for (const report of response.report) {
        if (typeof report.client_id !== 'number' || typeof report.frame !== 'number') continue;
        const key = `${report.client_id}:${report.frame}`;
        rows.set(key, {
            key,
            clientID: report.client_id,
            frame: report.frame,
            label: String(report.label ?? labels.get(report.client_id) ?? ''),
            proposal: proposals.get(key) ?? null,
            report,
        });
    }
    // A proposal the report does not describe still gets a row.
    proposals.forEach((proposal, key) => {
        if (!rows.has(key)) {
            rows.set(key, {
                key,
                clientID: proposal.client_id,
                frame: proposal.frame,
                label: labels.get(proposal.client_id) ?? '',
                proposal,
                report: null,
            });
        }
    });

    return {
        title: tool.scope === 'frame' ? `${tool.title} · frame ${frame}` : `${tool.title} · #${clientID}`,
        summary: response.summary,
        rows: [...rows.values()].sort((a, b) => a.frame - b.frame || a.clientID - b.clientID),
        elapsedMs: response.elapsed_ms,
    };
}
