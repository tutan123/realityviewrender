"""Depth-aware support from the resized Tesla B-pillar cameras.

All distances are in the approximate road reconstruction frame. Invalid and
moving pixels have zero static depth, including a margin at track boundaries.
"""
import cv2
import numpy as np


def side_geometry(inv,labels,cy=194.,focal=342.,height=1.28):
    if inv.shape!=labels.shape or inv.ndim!=2:
        raise ValueError('Expected matching side depth and instance masks')
    dy=(np.arange(len(inv),dtype='f')-cy)[:,None]
    static=cv2.dilate((labels!=0).astype('uint8'),np.ones((17,17),'uint8'))==0
    good=static&np.isfinite(inv)&(inv>0)
    # Use unoccluded lower pavement to estimate the VDA scale each frame.
    pavement=good&(dy>120)&(dy<222)
    if pavement.sum()<2000:return None,None
    slope=float(np.median((inv/np.maximum(dy,1))[pavement]))
    if not np.isfinite(slope) or slope<=1.e-6:return None,None
    disparity=np.where(good,inv/slope,0).astype('f')
    # Flat road has disparity equal to the row offset below the horizon.
    # Supporting that test with a local slope rejects walls and tree canopies.
    smooth=cv2.GaussianBlur(disparity,(13,13),3)
    grad=cv2.Sobel(smooth,cv2.CV_32F,0,1,ksize=3,scale=.125)
    road=good&(dy>32)&(np.abs(disparity-dy)<np.maximum(5.,dy*.14))&(grad>.48)&(grad<1.65)
    lifted=good&(disparity>dy+4)&(disparity>10)
    depth=np.where(lifted,height*focal/np.maximum(disparity,1),0).astype('f')
    return depth,road


def project_static(frame,depth,transform,K,image,valid,motion,scatter,close):
    """Forward-project finite depth, keeping only well-supported new pixels."""
    if depth is None:return 0
    tex=np.zeros_like(image)
    hit=np.zeros_like(valid)
    z=np.full(valid.shape,1.e6,'f')
    scatter(frame,depth,np.zeros_like(depth,dtype=bool),transform,K,tex,z,hit,0)
    hit=z<400
    dense=cv2.boxFilter(hit.astype('f'),-1,(7,7))>.36
    close(tex,hit,5)
    use=hit&dense&~valid&~motion
    image[use]=tex[use]
    valid[use]=True
    return int(use.sum())
