from engine import Img


def pipeline(img: Img) -> Img:
    a = img.img2img(temp=0.40, times=4)
    b = a.blend(img, 0.80)
    return b.img2img(temp=0.20, times=2)
