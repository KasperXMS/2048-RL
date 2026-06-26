"""Action constants and type aliases for the 2048 game environment."""

# Action constants
UP = 0
DOWN = 1
LEFT = 2
RIGHT = 3

# Action name mapping
ACTION_NAMES = {
    UP: "up",
    DOWN: "down",
    LEFT: "left",
    RIGHT: "right",
}

# Keyboard input to action mapping
KEY_TO_ACTION = {
    "w": UP,
    "s": DOWN,
    "a": LEFT,
    "d": RIGHT,
}
