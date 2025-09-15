import cv2
import pandas as pd
import numpy as np
img = cv2.imread("GT2.BMP")

cinza = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
imgmascara = np.where(cinza >= 180,255,0).astype(np.uint8)

sigmas = [2,4,8,16]
imagemsomadas = np.zeros_like(imgmascara,dtype=np.float32)

for s in sigmas:
    blur = cv2.GaussianBlur(imgmascara,(0,0),sigmaX=s,sigmaY=s)
    imagemsomadas += blur

imagemsomadas = cv2.merge([imagemsomadas,imagemsomadas,imagemsomadas])
imagemfinal = cv2.addWeighted(img.astype(np.float32),1.0,imagemsomadas,3.0,0)
imagemfinal = np.clip(imagemfinal,0,255).astype(np.uint8)

cv2.imshow("bloom usando gauss",imagemfinal)
cv2.waitKey(0)
cv2.destroyAllWindows()
