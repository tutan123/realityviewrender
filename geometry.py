"""RGB-D to target-space conditioning. OpenCV axes, metric camera-to-world poses."""
import argparse
import numpy as np


def intrinsics(K, n):
    return np.broadcast_to(K, (n,3,3)).astype(np.float32)


def project(rgb, depth, dynamic, K, c2w, target_K, target_c2w, lookback=5):
    # Current observations win. Earlier static observations only fill holes.
    n,h,w,_ = rgb.shape
    src_inv = np.linalg.inv(intrinsics(K, n))
    dst = intrinsics(target_K, n)
    pixels = np.indices((h,w),dtype=np.float32)[::-1].reshape(2,-1)
    uv1 = np.vstack([pixels, np.ones(h*w)]).astype(np.float32)
    out = np.zeros_like(rgb)
    covered = np.zeros((n,h,w),bool)
    motion = np.zeros_like(covered)
    for i in range(n):
        w2c = np.linalg.inv(target_c2w[i])
        for j in range(i,max(-1,i-lookback-1),-1):
            d = depth[j].ravel()
            keep = np.isfinite(d) & (d > 0)
            if j != i:
                keep &= ~dynamic[j].ravel().astype(bool)
            ids = np.flatnonzero(keep)
            x = (src_inv[j] @ uv1[:,ids]) * d[ids]
            t = w2c @ c2w[j]
            xyz = t[:3,:3] @ x + t[:3,3:4]
            pix = dst[i] @ xyz
            front = pix[2] > 1e-4
            ids, pix = ids[front], pix[:,front]
            u,v = np.rint(pix[:2]/pix[2]).astype(np.int64)
            valid = (u>=0)&(v>=0)&(u<w)&(v<h)
            dest = (u+w*v)[valid]
            # sort by destination, then z, and keep nearest point at each pixel
            order = np.lexsort((pix[2,valid],dest))
            unique, pos = np.unique(dest[order],return_index=True)
            fill = ~covered[i].ravel()[unique]
            dst_idx = unique[fill]
            src_idx = ids[valid][order[pos[fill]]]
            out[i].reshape(-1,3)[dst_idx] = rgb[j].reshape(-1,3)[src_idx]
            motion[i].ravel()[dst_idx] = dynamic[j].ravel()[src_idx]
            covered[i].ravel()[dst_idx] = True
            if covered[i].all():
                break
    return out,covered,motion


def rays(K, poses, height, width, reverse=False):
    y,x = np.mgrid[8:height:16,8:width:16]
    uv = np.stack([x,y,np.ones_like(x)],-1).reshape(-1,3).astype(np.float32)
    rotation = poses[:,:3,:3] @ np.linalg.inv(K)
    direction = uv @ rotation.transpose(0,2,1)
    direction /= np.linalg.norm(direction,axis=-1,keepdims=True)
    moment = np.cross(poses[:,None,:3,3],direction)
    pair = (direction,moment) if reverse else (moment,direction)
    return np.concatenate(pair,axis=-1).reshape(1,-1,6).astype(np.float32)


def window_rays(data, start, ref_indices, reverse, length=5):
    n,h,w = data['valid'].shape
    # Last RGB frame in each causal latent group. Repeat first pose at startup.
    target = np.arange(start,start+length)*4
    history = np.maximum(0, np.arange(start-3,start)*4)
    idx = np.concatenate([history,target,target])
    poses = np.concatenate([data['target_c2w'][idx],data['c2w'][ref_indices]])
    poses = np.linalg.inv(data['target_c2w'][target[0]]) @ poses
    K = np.concatenate([intrinsics(data['target_K'],n)[idx],
                        intrinsics(data['K'],n)[ref_indices]])
    return rays(K,poses,h,w,reverse)


def pack_masks(valid, motion, layout='ct', swap=False):
    # Each latent cell covers 4 x 8 x 8 pixels from each of two masks.
    n,h,w = valid.shape
    if n%4 != 1 or h%16 or w%16:
        raise ValueError('Need 4k+1 RGB frames and dimensions divisible by 16')
    x = np.stack([valid,motion] if not swap else [motion,valid])
    x = np.concatenate([np.repeat(x[:,:1],3,axis=1),x],axis=1)
    x = x.reshape(2,-1,4,h//8,8,w//8,8)
    axes = (0,2,4,6,1,3,5) if layout=='ct' else (2,0,4,6,1,3,5)
    return x.transpose(axes).reshape(1,512,-1,h//8,w//8).astype(np.float32)


def prepare(path, out):
    with np.load(path,allow_pickle=False) as raw:
        data = {k:raw[k] for k in ('rgb','K','c2w','target_c2w')}
        data['target_K'] = raw.get('target_K',data['K'])
        rgb = data['rgb']
        n,h,w,c = rgb.shape
        if c!=3 or rgb.dtype!=np.uint8 or h%16 or w%16 or n%20!=17:
            raise ValueError('RGB uint8 [17+20k,H,W,3], H and W divisible by 16')
        depth = raw['depth'].astype(np.float32)
        dynamic = raw.get('dynamic',np.zeros_like(depth,bool))
        if depth.shape != rgb.shape[:3] or dynamic.shape != depth.shape:
            raise ValueError('depth and dynamic must both be [T,H,W]')
        warp,valid,motion = project(rgb,depth,dynamic,data['K'],data['c2w'],
                                    data['target_K'],data['target_c2w'])
    np.savez(out,**data,warp=warp,valid=valid,motion=motion)
    print(f'{out}  valid coverage {valid.mean():.2%}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('input')
    parser.add_argument('output')
    args = parser.parse_args()
    prepare(args.input,args.output)
