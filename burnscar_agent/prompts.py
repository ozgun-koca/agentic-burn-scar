"""Every prompt the VLM receives. `ref` holds training-set reference values (TrainStats.ref)."""

COMPOSITE_NOTE = (
    "The picture is a satellite image tile of about 15 km by 15 km (30 m per pixel), shown as a false-colour composite: "
    "red channel = shortwave infrared (SWIR2), green channel = near infrared, blue channel = visible red. "
    "In this composite healthy vegetation is green, recent wildfire burn scars are dark red, magenta or maroon, "
    "bare soil and rock are pink or tan, water is black or dark blue, and clouds are white."
)

PERIMETER_NOTE = ("The reference maps are fire perimeters: they include small unburned patches inside a fire. "
                  "A good answer covers each whole burned area, interior included, rather than only its darkest parts.")


def single_pass_prompt(grid):
    return (
        f"{COMPOSITE_NOTE}\n"
        f"A {grid}x{grid} grid is drawn on the picture. Rows are labelled {chr(65)} to {chr(64 + grid)} from top to bottom, "
        f"columns 1 to {grid} from left to right. A cell is named by its row letter and column number, for example C7.\n"
        "Task: list every cell in which at least half of the area is wildfire burn scar. "
        'Answer as JSON: {"burned_cells": ["C7", "C8"]}. If you see no burn scar, return an empty list.'
    )


def select_prompt(areas):
    return (
        f"{COMPOSITE_NOTE}\n"
        "The picture has four panels. Top left is the scene. The other three panels show the same scene with candidate "
        "burn-scar areas outlined in yellow. The candidates come from the Normalized Burn Ratio with a strict (A), medium (B) "
        "and loose (C) threshold, after small gaps inside each area were filled. "
        f"Share of the tile marked: A {areas['A']}%, B {areas['B']}%, C {areas['C']}%.\n"
        f"{PERIMETER_NOTE} Do not choose a candidate that spills onto land that is clearly not burned, such as green fields, water or bright bare soil.\n"
        'Task: choose the candidate that matches the burn scars best. Answer as JSON: {"choice": "A" or "B" or "C", "reason": "<one sentence>"}.'
    )


def spectral_select_prompt(areas, rings, ref):
    b, o = ref["nbr_burn"], ref["nbr_other"]
    fmt = lambda r: f"mean NBR {r['mean_nbr']}" if r["mean_nbr"] is not None else "no pixels"
    return (
        select_prompt(areas).split("Task:")[0]
        + "Spectral check of the candidates, measured by a tool (lower NBR means more likely burned; labelled burn-scar pixels have "
        f"median NBR {b[1]} with quartiles {b[0]} to {b[2]}, unburned land has median {o[1]}):\n"
        f"- A covers {rings['A']['area_pct']}% of the tile, {fmt(rings['A'])}.\n"
        f"- B adds {rings['B minus A']['area_pct']}% of the tile beyond A, {fmt(rings['B minus A'])}.\n"
        f"- C adds {rings['C minus B']['area_pct']}% of the tile beyond B, {fmt(rings['C minus B'])}.\n"
        "An added ring whose NBR is close to burn-scar values usually belongs to the scar; one close to unburned values usually does not. "
        "Low NBR can also come from water, shadow or bare soil, so check the picture as well.\n"
        'Task: choose the candidate that matches the burn scars best. Answer as JSON: {"choice": "A" or "B" or "C", "reason": "<one sentence>"}.'
    )


def review_prompt(stats, allow_zoom, use_stats, ref):
    r = ref
    options = '"keep" or "drop" or "zoom"' if allow_zoom else '"keep" or "drop"'
    zoom_note = ' Answer "zoom" only if you need a magnified view before deciding.' if allow_zoom else ""
    view = ("The yellow outline marks one candidate region." if allow_zoom else
            "This is a magnified view of one candidate region. Left: false colour with the yellow outline. Right: the NBR index, darker means lower.")
    numbers = ""
    if use_stats:
        numbers = (
            f"Measured inside the outline: area {stats['area_pct']}% of the tile, mean NBR {stats['mean_nbr']}, mean NDVI {stats['mean_ndvi']}.\n"
            f"Reference from labelled training pixels, as median (25th to 75th percentile): "
            f"burn scar NBR {r['nbr_burn'][1]} ({r['nbr_burn'][0]} to {r['nbr_burn'][2]}), NDVI {r['ndvi_burn'][1]} ({r['ndvi_burn'][0]} to {r['ndvi_burn'][2]}); "
            f"not burned NBR {r['nbr_other'][1]} ({r['nbr_other'][0]} to {r['nbr_other'][2]}), NDVI {r['ndvi_other'][1]} ({r['ndvi_other'][0]} to {r['ndvi_other'][2]}).\n"
            "Low NBR also occurs on bare soil, rock and shadow, so use the picture as well as the numbers.\n"
        )
    return (
        f"{COMPOSITE_NOTE}\n{view} A spectral tool proposed it because its Normalized Burn Ratio (NBR) is low.\n"
        f"{numbers}{PERIMETER_NOTE} Keep a region that is part of a burned area even if some of it is less dark.\n"
        f"Task: decide whether the outlined region is a wildfire burn scar.{zoom_note} "
        f'Answer as JSON: {{"decision": {options}, "reason": "<one sentence>"}}.'
    )


def recheck_prompt(stats, first_reason, zoomed_view, ref):
    r = ref
    view = ("This is a magnified view of one candidate region. Left: false colour with the yellow outline. Right: the NBR index, darker means lower."
            if zoomed_view else "The yellow outline marks one candidate region.")
    return (
        f"{COMPOSITE_NOTE}\n{view}\n"
        f'You first judged that this region is not a burn scar: "{first_reason}"\n'
        f"The spectral check disagrees. The mean NBR inside the outline is {stats['mean_nbr']}, lower than the median NBR of labelled "
        f"burn-scar pixels ({r['nbr_burn'][1]}); unburned land has a median NBR of {r['nbr_other'][1]}. "
        f"The mean NDVI is {stats['mean_ndvi']} (burn scar median {r['ndvi_burn'][1]}, unburned median {r['ndvi_other'][1]}).\n"
        "Low NBR can also come from water, wet soil, dark rock or shadow, so look at the picture again before you decide.\n"
        f"{PERIMETER_NOTE}\n"
        'Task: give your final decision. Answer as JSON: {"decision": "keep" or "drop", "reason": "<one sentence>"}.'
    )
