# Sevilla-Lara et al. (WACV 2021; arXiv:1907.08340v2, Appendix) Something-Something temporal and static
# class NAMES. The appendix also gives indices, but they do not follow the SSv2 labels.json ids (checked:
# index lookup returns different classes), so classes are matched by name.
# "Lifting up one end of something, then letting it drop down" is listed in BOTH groups -> excluded from both.
TEMPORAL = [
    "Turning something upside down", "Approaching something with your camera",
    "Moving something away from the camera", "Moving away from something with your camera",
    "Moving something towards the camera", "Lifting something with something on it",
    "Moving something away from something", "Moving something closer to something", "Uncovering something",
    "Pretending to turn something upside down", "Covering something with something",
    "Lifting up one end of something, then letting it drop down",
    "Lifting something up completely without letting it drop down",
    "Moving something and something closer to each other", "Moving something and something away from each other",
    "Lifting something up completely, then letting it drop down", "Stuffing something into something",
    "Moving something and something so they collide with each other"]
STATIC = [
    "Folding something", "Turning the camera upwards while filming something",
    "Holding something next to something", "Pouring something into something", "Pretending to throw something",
    "Squeezing something", "Lifting up one end of something, then letting it drop down",
    "Holding something in front of something", "Touching (without moving) part of something",
    "Lifting up one end of something without letting it drop down", "Showing something next to something",
    "Poking something so that it falls over", "Wiping something off of something",
    "Scooping something up with something", "Letting something roll down a slanted surface",
    "Sprinkling something onto something", "Pushing something so it spins",
    "Twisting (wringing) something wet until water comes out"]
OVERLAP = sorted(set(TEMPORAL) & set(STATIC))
TEMPORAL = [c for c in TEMPORAL if c not in OVERLAP]
STATIC = [c for c in STATIC if c not in OVERLAP]
