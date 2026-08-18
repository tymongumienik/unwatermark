from engine import Img


def pipeline(img: Img) -> Img:
    return (
        img.img2img(temp=0.42, times=2)
        .img2img(temp=0.36, times=2)
        .img2img(temp=0.30, times=2)
        .img2img(temp=0.24, times=2)
    )
