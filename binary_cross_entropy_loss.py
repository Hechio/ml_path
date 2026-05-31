import numpy as np


def BCE_loss(y, y_hat):
    """
    Compute the binary cross-entropy (BCE) loss for a given target label and predicted probability.

    LBCE​(w)=−i=1∑n​(yi​log(y^​i​)+(1−yi​)log(1−y^​i​))

    Args:
        y: Target label (0 or 1)
        y_hat: Predicted probability

    Returns:
        BCE loss value
    """

    if y == 0:
        return -np.log(y_hat)
    else:
        return -np.log(1 - y_hat)


def binary_cross_entropy_loss():
    for y in [0, 1]:
        for y_hat  in [0.0001, 0.99]:
            print(f"y = {y}, y_hat = {y_hat}, BCE_loss = {BCE_loss(y, y_hat)}")