import cv2
import numpy as np
import pytest
from src.enhancement import equalize, correlate
from src.segmentation import otsu, sobel
from src.morphology import binary_op
from src.restoration import order_filter
from src.pipeline import run
from src.metrics import iou

X=np.array([[0,0,10],[0,10,10],[20,20,20]],np.uint8)

def test_equalize():
    assert np.array_equal(equalize(X),cv2.equalizeHist(X))
    assert equalize(X)[1,1]==128

def test_correlate():
    k=np.ones((3,3))/9
    y=correlate(X,k)
    assert y[1,1]==pytest.approx(10)
    assert np.allclose(y,cv2.filter2D(X,cv2.CV_64F,k,borderType=cv2.BORDER_REFLECT_101))

def test_otsu():
    x=np.array([[0,0,200],[0,200,200]],np.uint8)
    assert otsu(x)==0==cv2.threshold(x,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[0]

def test_sobel():
    y=sobel(X)
    assert y[1,1]==pytest.approx(np.hypot(30,70))
    assert np.allclose(y,np.hypot(cv2.Sobel(X,cv2.CV_64F,1,0),cv2.Sobel(X,cv2.CV_64F,0,1)))

def test_morphology():
    x=np.zeros((5,5),np.uint8); x[2,2]=1; k=np.ones((3,3),np.uint8)
    for op,fn in [('erosion',cv2.erode),('dilation',cv2.dilate)]:
        y=binary_op(x,k,op)
        assert y.sum()==(0 if op=='erosion' else 9)
        assert np.array_equal(y,fn(x,k,borderType=cv2.BORDER_CONSTANT,borderValue=0))

def test_median():
    x=np.pad(X,1,mode='reflect')
    y=order_filter(X)
    assert y[1,1]==10
    assert np.array_equal(y,cv2.medianBlur(x,3)[1:-1,1:-1])

def test_pipeline():
    x=np.full((64,64),220,np.uint8); x[20:40,20:40]=40
    for name in 'ABC':
        stages,m=run(x,name)
        assert stages['mask'].shape==x.shape and stages['mask'].dtype==bool
        assert m['area']==stages['mask'].sum()

def test_shape():
    with pytest.raises(ValueError): iou(np.zeros((2,1)),np.zeros((2,2)))
