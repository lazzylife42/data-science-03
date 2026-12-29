import math
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def load_dataset(path) -> pd.DataFrame:
	path = Path(path)
	if not path.exists():
		raise FileNotFoundError(f"Fichier introuvable : {path}")
	return pd.read_csv(path)


def load_or_exit(path) -> pd.DataFrame:
	"""Load a CSV, or exit with a readable message instead of a traceback."""
	try:
		return load_dataset(path)
	except (OSError, ValueError) as e:
		print(f"Error: {e}", file=sys.stderr)
		sys.exit(1)


def correlation_factor(x_val, y_val):
	x_mean = x_val.mean()
	y_mean = y_val.mean()
	covariance = sum((x - x_mean) * (y - y_mean) for x, y in zip(x_val, y_val))
	sum_sq_x = sum((x - x_mean) ** 2 for x in x_val)
	sum_sq_y = sum((y - y_mean) ** 2 for y in y_val)
	return covariance / math.sqrt(sum_sq_x * sum_sq_y)


def show_or_save(fig, filename):
	"""Show the figure, or save it when there is no screen (Agg backend)."""
	if matplotlib.get_backend().lower() == "agg":
		fig.savefig(filename, bbox_inches="tight")
		print(f"Pas d'affichage : graphe sauvé dans {filename}")
	else:
		plt.show()
	plt.close(fig)
