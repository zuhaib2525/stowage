#!/usr/bin/env python3
"""Draw a saved plan as an SVG: time runs to the right, memory upwards."""

import argparse
import pathlib

import stowage

WIDTH, HEIGHT, LEFT, BOTTOM = 1200, 520, 70, 40
COLOURS = ("#1f5b63", "#3f7f86", "#8a3b2c", "#c0694f", "#d9a05b", "#54325a", "#7d5a86", "#2f4d7a")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path)
    args = parser.parse_args()

    arena = stowage.Arena.load(args.plan)
    blocks = arena.trace.temporary
    end = max(b[1] for b in blocks)
    x_scale, y_scale = (WIDTH - LEFT - 10) / end, (HEIGHT - BOTTOM - 10) / arena.size
    shapes = []
    for (begin, finish, size), offset in zip(blocks, arena.offsets):
        height = size * y_scale
        if height < 0.35:  # thinner than a hairline
            continue
        x, width = LEFT + begin * x_scale, max((finish - begin) * x_scale, 0.4)
        y = HEIGHT - BOTTOM - offset * y_scale - height
        colour = COLOURS[size % 1009 % len(COLOURS)]
        shapes.append(f'<path d="M{x:.1f} {y:.1f}h{width:.1f}v{height:.1f}h-{width:.1f}z" fill="{colour}"/>')
    ticks = []
    step = next(s for s in (10, 25, 50, 100, 200, 500, 1000) if arena.size / 2**20 / s <= 8)
    for mebibytes in range(0, int(arena.size / 2**20) + 1, step):
        y = HEIGHT - BOTTOM - mebibytes * 2**20 * y_scale
        ticks.append(f'<path d="M{LEFT - 5} {y:.1f}h5" stroke="#777"/>'
                     f'<text x="{LEFT - 9}" y="{y + 4:.1f}" text-anchor="end">{mebibytes}</text>')
    args.output.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
        'font-family="system-ui, sans-serif" font-size="13" fill="#777">'
        f'<path d="M{LEFT} {HEIGHT - BOTTOM}V10H{WIDTH - 10}V{HEIGHT - BOTTOM}z" fill="#777" opacity=".12"/>'
        f'<g stroke="#fff" stroke-width=".25">{"".join(shapes)}</g>{"".join(ticks)}'
        f'<text x="{LEFT}" y="{HEIGHT - 14}">start of the step</text>'
        f'<text x="{WIDTH - 10}" y="{HEIGHT - 14}" text-anchor="end">end of the step</text>'
        f'<text transform="translate(16 {HEIGHT / 2}) rotate(-90)" text-anchor="middle">MiB</text></svg>\n')


if __name__ == "__main__":
    main()
