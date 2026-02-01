import numpy as np

def strokes_to_svg_path(strokes, height=100):
    """
    Converts a sequence of [dx, dy, eos] strokes into an SVG path string.
    
    Args:
        strokes: np.array of shape [N, 3]
        height: Vertical scale/offset to prevent negative coordinates in SVG view.
    """
    if len(strokes) == 0:
        return ""
    
    # Convert offsets to absolute coordinates
    coords = np.cumsum(strokes[:, :2], axis=0)
    
    # SVG y-coordinates are inverted compared to standard plots
    x_coords = coords[:, 0]
    y_coords = coords[:, 1]
    
    path_data = []
    
    start_new_stroke = True
    
    for i in range(len(strokes)):
        x, y = x_coords[i], y_coords[i]
        eos = strokes[i, 2]
        
        if start_new_stroke:
            path_data.append(f"M {x:.2f} {y:.2f}")
            start_new_stroke = False
        else:
            path_data.append(f"L {x:.2f} {y:.2f}")
        
        if eos == 1:
            start_new_stroke = True
            
    return " ".join(path_data)
