from engine import Img


def pipeline(img: Img) -> Img:
    result = img
    for _ in range(5):
        result = result.img2img(temp=0.34, times=2)
    return result
