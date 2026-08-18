from engine import Img


def pipeline(img: Img) -> Img:
    return img.img2img(temp=0.40, times=8)
