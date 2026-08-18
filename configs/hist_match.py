from engine import Img, np


def pipeline(img: Img) -> Img:
    proc = img.img2img(temp=0.40, times=5)
    # Match histogram of each channel to original
    result = np.zeros_like(proc.arr)
    for c in range(3):
        orig = img.arr[:, :, c].ravel()
        proc_c = proc.arr[:, :, c].ravel()
        # Sort both and map
        s_orig = np.sort(orig)
        ranks = np.argsort(np.argsort(proc_c))
        result[:, :, c] = s_orig[ranks].reshape(proc.arr.shape[:2])
    return Img(result.clip(0, 1))
