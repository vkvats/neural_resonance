import argparse, os, random, glob, math, warnings
import numpy as np
from scipy import linalg
from scipy.linalg import sqrtm
import blobfile as bf
from PIL import Image


class FIDStatistics:

    def frechet_distance(self, gen, ref, eps=1e-6):
        """
        Compute the Frechet distance between two sets of statistics.
        """
        # https://github.com/bioinf-jku/TTUR/blob/73ab375cdf952a12686d9aa7978567771084da42/fid.py#L132
        mu1, sigma1 = ref[0], ref[1] 
        mu2, sigma2 = gen[0], gen[1]

        mu1 = np.atleast_1d(mu1)
        mu2 = np.atleast_1d(mu2)

        sigma1 = np.atleast_2d(sigma1)
        sigma2 = np.atleast_2d(sigma2)

        assert (
            mu1.shape == mu2.shape
        ), f"Training and test mean vectors have different lengths: {mu1.shape}, {mu2.shape}"
        assert (
            sigma1.shape == sigma2.shape
        ), f"Training and test covariances have different dimensions: {sigma1.shape}, {sigma2.shape}"

        diff = mu1 - mu2

        # product might be almost singular
        covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
        if not np.isfinite(covmean).all():
            msg = (
                "fid calculation produces singular product; adding %s to diagonal of cov estimates"
                % eps
            )
            warnings.warn(msg)
            offset = np.eye(sigma1.shape[0]) * eps
            covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

        # numerical error might give slight imaginary component
        if np.iscomplexobj(covmean):
            # if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            #     m = np.max(np.abs(covmean.imag))
            #     raise ValueError("Imaginary component {}".format(m))
            covmean = covmean.real

        tr_covmean = np.trace(covmean)

        return diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean
    
    ## Functions 
    def compute_mu_sigma(self, activations):
        mu = np.mean(activations, axis=0)
        sigma = np.cov(activations, rowvar=False)
        return mu, sigma

    def compute_fid_score(self, generated, observed):
        ## Estimate MU and Sigma for activations 
        mu_gen, sigma_gen = self.compute_mu_sigma(generated)
        mu_ref, sigma_ref = self.compute_mu_sigma(observed)
        ## estimate score 
        fid_ = self.frechet_distance(ref=(mu_ref, sigma_ref), 
                                     gen=(mu_gen, sigma_gen))

        return fid_
    
    def compute(self, generated, referenced): 
        assert len(generated) == len(referenced), "Length of generated and references set of features must match !!"
        fid_score_list = [] 
        for gen, prev in zip(generated, referenced): 
            fid = self.compute_fid_score(generated=gen, observed=prev)
            fid_score_list.append(fid)
        return fid_score_list
        # sp1_gen, sp2_gen, sp3_gen = generated
        # sp1_prev, sp2_prev, sp3_prev = referenced
        # FID_ = FIDStatistics()
        # fid1 = FID_.compute_fid_score(generated=sp1_gen, observed=sp1_prev)
        # fid2 = FID_.compute_fid_score(generated=sp2_gen, observed=sp2_prev)
        # fid3 = FID_.compute_fid_score(generated=sp3_gen, observed=sp3_prev)
        # print(f"FID: {fid1}, sFID x3: {fid2}, sFID maxPool2: {fid3}")
        # return fid1, fid2, fid3