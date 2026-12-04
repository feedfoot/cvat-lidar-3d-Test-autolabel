// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// CVAT cuboid points <-> a box with named fields. CVAT stores [x, y, z, rx, ry, rz, sx, sy, sz, 0 x 7];
// the 3D canvas applies the angles in three.js order 'XYZ' (R = Rx(rx) Ry(ry) Rz(rz)). The same
// conversion lives in the sidecar (app/modules/lidar_3d/tools/boxes.py).

export interface Cuboid {
    x: number;
    y: number;
    z: number;
    l: number;
    w: number;
    h: number;
    yaw: number;
    pitch: number;
    roll: number;
}

export const CUBOID_POINTS_LENGTH = 16;

export function fromPoints(points: number[]): Cuboid {
    if (points.length < 9) throw new Error(`A cuboid has at least 9 values, got ${points.length}`);
    return {
        x: points[0],
        y: points[1],
        z: points[2],
        roll: points[3],
        pitch: points[4],
        yaw: points[5],
        l: Math.abs(points[6]),
        w: Math.abs(points[7]),
        h: Math.abs(points[8]),
    };
}

export function toPoints(box: Cuboid, template: number[] = []): number[] {
    const out = [box.x, box.y, box.z, box.roll, box.pitch, box.yaw, box.l, box.w, box.h, ...template.slice(9)];
    while (out.length < CUBOID_POINTS_LENGTH) out.push(0);
    return out.slice(0, CUBOID_POINTS_LENGTH);
}

// The box's own up axis in the LiDAR frame: R @ [0, 0, 1] = Rx(roll) Ry(pitch) [0, 0, 1].
export function upAxis(box: Cuboid): [number, number, number] {
    return [
        Math.sin(box.pitch),
        -Math.sin(box.roll) * Math.cos(box.pitch),
        Math.cos(box.roll) * Math.cos(box.pitch),
    ];
}

export function bottomCentre(box: Cuboid): [number, number, number] {
    const up = upAxis(box);
    const half = box.h / 2;
    return [box.x - up[0] * half, box.y - up[1] * half, box.z - up[2] * half];
}

// A new height with the bottom face kept where it is (the box grows or shrinks upwards).
export function withHeightKeepBottom(box: Cuboid, height: number): Cuboid {
    const up = upAxis(box);
    const shift = (height - box.h) / 2;
    return {
        ...box,
        h: height,
        x: box.x + up[0] * shift,
        y: box.y + up[1] * shift,
        z: box.z + up[2] * shift,
    };
}
