from engine import Img


def pipeline(img: Img) -> Img:
    a = img.img2img(temp=0.44, times=4)
    b = a.blend(img, 0.70)
    return b.img2img(temp=0.20, times=1, quiet=True)
