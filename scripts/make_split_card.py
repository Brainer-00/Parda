"""Generate an entirely fictional layout with separate labels and values."""
from pathlib import Path
import cv2
import numpy as np


def sample():
    image = np.full((600,1000,3),245,np.uint8)
    labels = [
        ("FICTIONAL DEMONSTRATION CARD",60,60,1.2),
        ("Name",60,130,.65), ("Father Name",60,220,.65),
        ("Reg #",60,320,.65), ("Res. Address",60,375,.65),
        ("In case of emergency, please inform",60,440,.65),
    ]
    fields = [
        ("name","Example Student",62,170,.95),
        ("name","Example Guardian",62,260,.95),
        ("student_id","12345678",240,320,.9),
        ("address","House X, Sample Block",240,375,.85),
        ("phone","Sample Parent 0300-0000000",110,480,.85),
    ]
    label_mask = np.zeros(image.shape[:2],np.uint8)
    for text,x,y,scale in labels:
        cv2.putText(image,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,(30,)*3,2,cv2.LINE_AA)
        cv2.putText(label_mask,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,255,2,cv2.LINE_AA)
    annotations = []
    for category,text,x,y,scale in fields:
        cv2.putText(image,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,(30,)*3,2,cv2.LINE_AA)
        mask = np.zeros_like(label_mask)
        cv2.putText(mask,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,255,2,cv2.LINE_AA)
        annotations.append((category,mask))
    return image,label_mask,annotations


if __name__ == "__main__":
    path = Path("local/split-card.png")
    path.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(path),sample()[0]):
        raise SystemExit("Could not write fictional fixture")
    print("Created local/split-card.png")
