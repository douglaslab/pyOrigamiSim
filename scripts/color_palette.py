#!/usr/bin/env python3
"""Custom color palette for consistent visualization across modsim2."""

# Custom color palette designed for optimal visual distinction
# Colors are specified as RGB tuples in 0-1 range
CUSTOM_COLORS = [
    (0.000, 0.400, 0.800),  # #0066cc Blue
    (0.722, 0.020, 0.424),  # #b8056c Magenta
    (0.012, 0.714, 0.635),  # #03b6a2 Cyan
    (0.969, 0.263, 0.031),  # #f74308 Orange-red
    (0.969, 0.576, 0.118),  # #f7931e Orange
    (0.667, 0.667, 0.000),  # #aaaa00 Yellow-green
    (0.341, 0.733, 0.000),  # #57bb00 Green
    (0.000, 0.447, 0.000),  # #007200 Dark green
    (0.090, 0.000, 0.871),  # #1700de Dark Blue
    (0.451, 0.000, 0.871),  # #7300de Purple
    (0.200, 0.200, 0.200),  # #333333 Dark gray
    (0.533, 0.533, 0.533),  # #888888 Light gray
    (0.800, 0.000, 0.000),  # #cc0000 Red
]

# Hex values for reference
HEX_COLORS = [
    '#0066cc',  # Blue
    '#b8056c',  # Magenta
    '#03b6a2',  # Cyan
    '#f74308',  # Orange-red
    '#f7931e',  # Orange
    '#aaaa00',  # Yellow-green
    '#57bb00',  # Green
    '#007200',  # Dark green
    '#1700de',  # Dark Blue
    '#7300de',  # Purple
    '#333333',  # Dark gray
    '#888888',  # Light gray
    '#cc0000',  # Red
]

# Color names for documentation
COLOR_NAMES = [
    'Blue',
    'Magenta',
    'Cyan',
    'Orange-red',
    'Orange',
    'Yellow-green',
    'Green',
    'Dark green',
    'Dark Blue',
    'Purple',
    'Dark gray',
    'Light gray',
    'Red',
]


def get_colors(n: int):
    """Get the first n colors from the custom palette.
    
    Args:
        n: Number of colors needed
        
    Returns:
        List of RGB tuples (values in 0-1 range)
    """
    if n > len(CUSTOM_COLORS):
        raise ValueError(f"Requested {n} colors but only {len(CUSTOM_COLORS)} are available")
    return CUSTOM_COLORS[:n]


def get_color_by_index(index: int):
    """Get a specific color by its index.
    
    Args:
        index: Color index (0-based)
        
    Returns:
        RGB tuple (values in 0-1 range)
    """
    if index >= len(CUSTOM_COLORS):
        raise ValueError(f"Color index {index} out of range. Only {len(CUSTOM_COLORS)} colors available")
    return CUSTOM_COLORS[index]


def get_hex_colors(n: int):
    """Get the first n colors as hex strings.
    
    Args:
        n: Number of colors needed
        
    Returns:
        List of hex color strings
    """
    if n > len(HEX_COLORS):
        raise ValueError(f"Requested {n} colors but only {len(HEX_COLORS)} are available")
    return HEX_COLORS[:n]


def rgb_to_hex(rgb):
    """Convert RGB tuple (0-1 range) to hex string.
    
    Args:
        rgb: Tuple of (r, g, b) values in 0-1 range
        
    Returns:
        Hex color string (e.g., '#0066cc')
    """
    r, g, b = rgb
    return f'#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}'


def hex_to_rgb(hex_color):
    """Convert hex string to RGB tuple (0-1 range).
    
    Args:
        hex_color: Hex color string (e.g., '#0066cc')
        
    Returns:
        Tuple of (r, g, b) values in 0-1 range
    """
    hex_color = hex_color.lstrip('#')
    return tuple(int(hex_color[i:i+2], 16) / 255.0 for i in (0, 2, 4))