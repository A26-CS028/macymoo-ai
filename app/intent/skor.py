import numpy as np


def skor_intent(jarak) -> np.ndarray:
    """Softmax dari decision_function. Sama untuk LogReg dan SVM, jadi ambang tidak bergantung model.

    File ini sengaja tidak mengimpor app.config, supaya training tidak butuh INTERNAL_SECRET.
    """
    z = np.asarray(jarak, dtype=float)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)
