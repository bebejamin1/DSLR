
import fire

from dslr.logistique.logreg_predict import logreg_predict
from dslr.logistique.logreg_train import logreg_train
from dslr.parsing.parser import parser
from dslr.visual.describe import describe
from dslr.visual.histogram import histogram
from dslr.visual.scatter_plot import scatter_plot
from dslr.visual.pair_plot import pair_plot

WEIGHTS_PATH = "data/weights.json"

# *****************************************************************************
# *                                DSLR()                                     *
# *                                                                           *


class DSLR:
    def __init__(self, trainpath: str = "data/datasets/dataset_train.csv",
                 testpath: str = "data/datasets/dataset_test.csv"):
        self.trainpath = trainpath
        self.testpath = testpath

    @staticmethod
    def _path(path, default) -> str:
        """Toujours une chaîne : fire transforme "0" en int et open(0) lirait
        le terminal."""
        return str(path if path is not None else default)

# ============================== visual =======================================

    def describe(self, dataset: str = None) -> None:
        describe(parser(self._path(dataset, self.trainpath)))

    def histogram(self, dataset: str = None) -> None:
        histogram(parser(self._path(dataset, self.trainpath)))

    def scatter_plot(self, dataset: str = None) -> None:
        scatter_plot(parser(self._path(dataset, self.trainpath)))

    def pair_plot(self, dataset: str = None) -> None:
        pair_plot(parser(self._path(dataset, self.trainpath)))

# =========================== logreg_train ====================================

    def logreg_train(self, dataset: str = None, algo: str = "batch",
                     weights: str = WEIGHTS_PATH) -> None:
        students = parser(self._path(dataset, self.trainpath))
        logreg_train(students, algo, self._path(weights, WEIGHTS_PATH))

# ========================== logreg_predict ===================================

    def logreg_predict(self, dataset: str = None,
                       weights: str = WEIGHTS_PATH) -> None:
        students = parser(self._path(dataset, self.testpath))
        logreg_predict(students, self._path(weights, WEIGHTS_PATH))


# *****************************************************************************
# *                                main()                                     *
# *                                                                           *

if __name__ == "__main__":
    """Point d'entrée de la commande dslr et de python -m dslr."""
    rs = "\033[0m"
    r = "\033[31m\033[5m\033[1m"
    try:
        fire.Fire(DSLR)
    except KeyboardInterrupt:
        print(f"\n{r}[INTERRUPTED]{rs}")
    except Exception as e:
        print(f"{r}[ERROR]:{rs}" + "\n" + f"{e}")
