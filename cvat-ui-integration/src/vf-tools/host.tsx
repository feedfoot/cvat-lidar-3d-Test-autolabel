// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// Mounted once in the 3D workspace: loads the sidecar's tool list, owns the preview dialog, and binds
// the tool shortcuts. Menus call requestTool(); the host runs the tool and shows its preview.

import React, { useCallback, useEffect, useState } from 'react';
import { useSelector } from 'react-redux';
import message from 'antd/lib/message';
import notification from 'antd/lib/notification';

import { CombinedState } from 'reducers';
import { getCVATStore } from 'cvat-store';
import GlobalHotKeys, { KeyMapItem } from 'utils/mousetrap-react';
import { subKeyMap } from 'utils/component-subkeymap';
import { ShortcutScope } from 'utils/enums';
import { registerComponentShortcuts } from 'actions/shortcuts-actions';

import { listTools, loadedTools } from './api';
import { applyProposals } from './apply';
import PreviewDialog, { PreviewData, PreviewRow } from './preview-dialog';
import { runSidecarTool } from './run';
import { isToolAvailable, toolById } from './tools';
import './vf-tools.scss';

export const componentShortcuts: Record<string, KeyMapItem> = {
    VF_SET_GROUND_ANCHOR: {
        name: 'Set as ground anchor',
        description: 'Use the active box as a ground anchor for the boxes around it, or stop using it',
        sequences: ['alt+b'],
        scope: ShortcutScope['3D_ANNOTATION_WORKSPACE'],
    },
    VF_FOLLOW_GROUND_ANCHOR: {
        name: 'Follow ground anchor',
        description: 'Pick the boxes that follow the active anchor; press again to fit them',
        sequences: ['alt+f'],
        scope: ShortcutScope['3D_ANNOTATION_WORKSPACE'],
    },
};

registerComponentShortcuts(componentShortcuts);

type Runner = (toolId: string, clientID: number) => void;
let runner: Runner | null = null;

// Called by menus. Does nothing visible when the host is not mounted (not a 3D job).
export function requestTool(toolId: string, clientID: number): void {
    if (runner) runner(toolId, clientID);
}

function errorText(error: unknown): string {
    return error instanceof Error ? error.message : String(error);
}

export default function VfToolsHost(): JSX.Element {
    const keyMap = useSelector((state: CombinedState) => state.shortcuts.keyMap);
    const [preview, setPreview] = useState<PreviewData | null>(null);
    // A new key per result, so the dialog starts with that result's rows selected.
    const [previewKey, setPreviewKey] = useState(0);
    const [applying, setApplying] = useState(false);

    useEffect(() => {
        listTools().catch((error) => {
            // The menu shows every tool greyed out; say why once.
            notification.warning({
                message: 'Annotation tools are unavailable',
                description: errorText(error),
            });
        });
    }, []);

    const run = useCallback<Runner>((toolId, clientID) => {
        const tool = toolById(toolId);
        if (!tool || !isToolAvailable(tool, loadedTools())) return;
        const hide = message.loading(`${tool.title}…`, 0);
        runSidecarTool(tool, clientID).then((data) => {
            setPreviewKey((key) => key + 1);
            setPreview(data);
        }).catch((error) => {
            notification.error({ message: `${tool.title} failed`, description: errorText(error) });
        }).finally(hide);
    }, []);

    useEffect(() => {
        runner = run;
        return () => { if (runner === run) runner = null; };
    }, [run]);

    const apply = useCallback((rows: PreviewRow[]) => {
        const job = getCVATStore().getState().annotation.job.instance;
        if (!job) return;
        setApplying(true);
        applyProposals(job, rows.map((row) => row.proposal!)).then((result) => {
            setPreview(null);
            if (result.applied) {
                message.success(`Applied to ${result.applied} box(es) on ${result.frames} frame(s). Ctrl+Z undoes it.`);
            }
            if (result.skipped.length) {
                notification.warning({
                    message: `${result.skipped.length} box(es) not applied`,
                    description: (
                        <div className='vf-tools-lines'>
                            {result.skipped.slice(0, 5)
                                .map(({ proposal, reason }) => `#${proposal.client_id}, frame ${proposal.frame}: ${reason}`)
                                .join('\n')}
                        </div>
                    ),
                });
            }
        }).catch((error) => {
            notification.error({ message: 'Could not apply the result', description: errorText(error) });
        }).finally(() => setApplying(false));
    }, []);

    const notYet = (event?: KeyboardEvent): void => {
        event?.preventDefault();
        message.info('Ground anchors are not available yet.');
    };

    return (
        <>
            <GlobalHotKeys
                keyMap={subKeyMap(componentShortcuts, keyMap)}
                handlers={{ VF_SET_GROUND_ANCHOR: notYet, VF_FOLLOW_GROUND_ANCHOR: notYet }}
            />
            {preview ? (
                <PreviewDialog
                    key={previewKey}
                    data={preview}
                    applying={applying}
                    onApply={apply}
                    onCancel={() => setPreview(null)}
                />
            ) : null}
        </>
    );
}
