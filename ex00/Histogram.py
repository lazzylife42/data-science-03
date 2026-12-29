import matplotlib.pyplot as plt
import seaborn as sns

from utils.utils import ROOT, load_or_exit, show_or_save


def plot_grid(columns, plot_func, filename, nrows=6, ncols=5):
	fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(12, 12))
	axes = axes.flatten()

	for i, col in enumerate(columns):
		plot_func(col, axes[i])
		axes[i].set_title(col)

	plt.tight_layout()
	show_or_save(fig, filename)


def main():
	df_test = load_or_exit(ROOT / "Test_knight.csv")
	df_train = load_or_exit(ROOT / "Train_knight.csv")

	plot_grid(
		df_test.columns,
		lambda col, ax: sns.histplot(data=df_test[col], bins=30, ax=ax),
		"histogram_test.svg",
	)

	def plot_by_knight(col, ax):
		sns.histplot(
			data=df_train,
			x=col,
			hue="knight",
			palette={"Sith": "red", "Jedi": "blue"},
			bins=30,
			ax=ax,
		)

	features = df_train.columns.drop("knight")
	plot_grid(features, plot_by_knight, "histogram_train.svg")


if __name__ == "__main__":
	main()
