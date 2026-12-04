// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// Development builds only: exposes the redux store and the open job as `window.vfDebug`, to try the
// annotation tools from the browser console. Production builds drop this (NODE_ENV is 'production').

import { getCVATStore } from 'cvat-store';

export default function installDevDebug(): void {
    if (process.env.NODE_ENV !== 'development') return;
    const store = getCVATStore();
    (window as any).vfDebug = {
        store,
        job: () => store.getState().annotation.job.instance,
    };
}
