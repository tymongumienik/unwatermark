from engine import Img


def pipeline(img: Img) -> Img:
    a = img.img2img(temp=0.36, times=3)
    b = a.img2img(temp=0.36, times=3)
    return b.img2img(temp=0.36, times=3)
