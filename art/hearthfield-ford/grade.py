"""The camera grade, shared by the scene builder and the sky painter.

The sky panorama is painted in the colours it should have on screen. texgen.py then undoes this
grade, so the picture comes out as painted once the camera has applied it.
"""
SKY_STRENGTH = 6.0              # strength of the painted sky as the camera sees it
EXPOSURE = -1.75                # scene exposure in stops
WHITE_LEVEL = (1.62, 1.1, 0.8)  # white point of the colour curve: warm lights lean orange, shadows blue
BLOOM_THRESHOLD = 3.5           # only the flame, the windows and the moon glow (a value before exposure)
BLOOM_STRENGTH = 0.28
