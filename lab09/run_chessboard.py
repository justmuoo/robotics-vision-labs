from argparse import Namespace
from pathlib import Path
from exp09 import OUTPUT, chessboard

folder = Path(__file__).resolve().parent
image = folder / "images" / "chessboard.png"

OUTPUT.mkdir(exist_ok=True)
chessboard(Namespace(image=image, cols=11, rows=8))
