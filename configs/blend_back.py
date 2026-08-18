from engine import Img


def pipeline(img: Img) -> Img:
    processed = img.img2img(temp=0.40, times=3)
    return processed.blend(img, 0.85)
