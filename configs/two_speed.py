from engine import Img


def pipeline(img: Img) -> Img:
    a = img.img2img(temp=0.40, times=2)
    b = a.blend(img, 0.70)
    return b.img2img(temp=0.28, times=3)
