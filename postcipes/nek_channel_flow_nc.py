# This file is part of postcipes
# (c) 2021 Timofey Mukha
# The code is released under the MIT Licence.
# See LICENCE.txt and the Legal section in the README for more information

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from .postcipe import Postcipe
import numpy as np
import h5py
import pymech
import pymech.dataset as ds
from os.path import join
from scipy.interpolate import interp1d
import glob
from scipy.special import roots_jacobi
import xarray as xr

__all__ = ["NekChannelFlowNc", "gll", "gll_int", "lagrange_interpolate"]


def gll_int(f, a, b):
    """Integrate f from a to b using its values at gll points."""
    n = f.size
    x, w = gll(n)
    return 0.5 * (b - a) * np.sum(f * w)


def gll(n):
    """Compute the points and weights of the Gouss-Lenendre-Lobbato quadrature

    Parameters
    ----------
        n, int
        The number of points.

    """
    # Special case
    if n == 2:
        return np.array([-1, 1]), np.array([1, 1])

    x, w = roots_jacobi(n - 2, 1, 1)
    for i in range(x.size):
        w[i] /= 1 - x[i] ** 2

    x = np.append(-1, np.append(x, 1))
    w = np.append(2 / (n * (n - 1)), np.append(w, 2 / (n * (n - 1))))
    return x, w


def lagrange_interpolate(y, coeffs, lx1, ppelem=None):
    nely = y.size / lx1
    offset = 0

    if ppelem is None:
        ppelem = 10 * lx1

    totaly = []
    vals = []
    for e in range(int(nely)):
        ind = np.arange(offset, offset + lx1)
        ylocal = np.linspace(y[ind[0]], y[ind[-1]], ppelem)
        totaly.append(ylocal)
        vals.append(np.poly1d(coeffs[e])(ylocal))
        offset += lx1
    return np.array(totaly).flatten(), np.array(vals).flatten()


class NekChannelFlowNc(Postcipe):
    def __init__(
        self: str,
        path: str,
        basename: str,
        n: int,
        starttime=0,
        endtime=None,
        lx1=8,
        nu=None,
        scalar=False,
    ):
        """
        Parameters:
            path (str):         path to location of sts files
            basename (str):     case name (prefix of the sts files)
            n (int):            resolution of the caes (number of elements)
            starttime (float):  first point in time to include in average
            lx1 (int):          polynome order of solution
            `
        """
        Postcipe.__init__(self)

        self.case = path
        self.basename = basename
        self.nu = nu
        self.lx1 = lx1

        datafiles = glob.glob(
            join(self.case, "sts" + basename + "[0-1].f[0-9][0-9][0-9][0-9][0-9]")
        )  # Filenames

        print("Reading datasets")
        # Read datasets with pymech
        datasets = []
        BLH = []
        for i in datafiles:
            data = ds.open_dataset(i)

            # data["s56"] -= data["s55"] ** 2
            if scalar:
                print("Including scalar field")
                drop = [
                    "s04",
                    "s08",
                    "s12",
                    "s13",
                    "s14",
                    "s15",
                    "s16",
                    "s17",
                    "s18",
                    "s19",
                    "s20",
                    "s21",
                    "s22",
                    "s23",
                    "s24",
                    "s26",
                    "s27",
                    "s28",
                    "s29",
                    "s30",
                    "s31",
                    "s32",
                    "s33",
                    "s34",
                    "s35",
                    "s36",
                    "s37",
                    "s38",
                    "s39",
                    "s40",
                    "s41",
                    "s42",
                    "s43",
                    "s44",
                ]

                data = data.drop_vars(drop)

                data = data.rename_vars(
                    {
                        "s01": "u",
                        "s02": "v",
                        "s03": "w",
                        "s05": "uu",
                        "s06": "vv",
                        "s07": "ww",
                        "s09": "uv",
                        "s10": "vw",
                        "s11": "uw",
                        "s25": "vvv",
                        "s45": "nutotdudx",
                        "s46": "nutotdudy",
                        "s47": "nutotdudz",
                        "s48": "nutotdvdx",
                        "s49": "nutotdvdy",
                        "s50": "nutotdvdz",
                        "s51": "nutotdwdx",
                        "s52": "nutotdwdy",
                        "s53": "nutotdwdz",
                        "s54": "nutot",
                        "s55": "t",
                        "s56": "tt",
                        "s57": "ttt",
                        "s58": "tttt",
                        "s59": "tu",
                        "s60": "tv",
                        "s61": "tw",
                        "s62": "dtdx",
                        "s63": "dtdy",
                        "s64": "dtdz",
                        "s65": "xitotdtdx",
                        "s66": "xitotdtdy",
                        "s67": "xitotdtdz",
                        "s68": "xitot",
                        "s69": "taux",
                        "s70": "tauy",
                        "s71": "tauz",
                        "s72": "s",
                        "s73": "ss",
                        "s74": "sss",
                        "s75": "ssss",
                        "s76": "su",
                        "s77": "sv",
                        "s78": "sw",
                        "s79": "dsdx",
                        "s80": "dsdy",
                        "s81": "dsdz",
                        "s82": "kdsdx",  # k = sgs diffusivity for s
                        "s83": "kdsdy",
                        "s84": "kdsdz",
                    }
                )

                data["tttt"] = -data.t**4
                data["ss"] = -data.s**2
                data["sss"] = -data.s**3
                data["ssss"] = -data.s**4
                data["su"] = -data.s * data.u
                data["sv"] = -data.s * data.v
                data["sw"] = -data.s * data.w

            else:
                drop = [
                    "s04",
                    "s08",
                    "s12",
                    "s13",
                    "s14",
                    "s15",
                    "s16",
                    "s17",
                    "s18",
                    "s19",
                    "s20",
                    "s21",
                    "s22",
                    "s23",
                    "s24",
                    "s26",
                    "s27",
                    "s28",
                    "s29",
                    "s30",
                    "s31",
                    "s32",
                    "s33",
                    "s34",
                    "s35",
                    "s36",
                    "s37",
                    "s38",
                    "s39",
                    "s40",
                    "s41",
                    "s42",
                    "s43",
                    "s44",
                ]

                data = data.drop_vars(drop)

                data = data.rename_vars(
                    {
                        "s01": "u",
                        "s02": "v",
                        "s03": "w",
                        "s05": "uu",
                        "s06": "vv",
                        "s07": "ww",
                        "s09": "uv",
                        "s10": "vw",
                        "s11": "uw",
                        "s25": "vvv",
                        "s45": "nutotdudx",
                        "s46": "nutotdudy",
                        "s47": "nutotdudz",
                        "s48": "nutotdvdx",
                        "s49": "nutotdvdy",
                        "s50": "nutotdvdz",
                        "s51": "nutotdwdx",
                        "s52": "nutotdwdy",
                        "s53": "nutotdwdz",
                        "s54": "nutot",
                        "s67": "taux",
                        "s68": "tauy",
                        "s69": "tauz",
                        "s55": "t",
                        "s56": "tt",
                        "s57": "tu",
                        "s58": "tv",
                        "s59": "tw",
                        "s60": "dtdx",
                        "s61": "dtdy",
                        "s62": "dtdz",
                        "s63": "xitotdtdx",
                        "s64": "xitotdtdy",
                        "s65": "xitotdtdz",
                        "s66": "xitot",
                    }
                )

            data["uu"] -= data.u**2
            data["vv"] -= data.v**2
            data["ww"] -= data.w**2
            data["uv"] -= data.u * data.v
            data["uw"] -= data.u * data.w
            data["vw"] -= data.v * data.w
            data["vvv"] -= data.v**3

            data["tt"] -= data.t**2
            data["tu"] -= data.t * data.u
            data["tv"] -= data.t * data.v
            data["tw"] -= data.t * data.w

            # BLH.append(
            #     data.y.isel(y=data["dtdy"].argmax(dim="y"))
            #     .rename("z_i")
            #     .mean(["x", "z"])
            # )
            BLH.append(
                data.y.isel(y=data["tt"].argmax(dim="y"))
                .rename("z_i")
                .mean(["x", "z"])
            )

            datasets.append(
                data.assign_coords(
                    {
                        "x_index": ("x", [i for i in range(data.x.shape[0])]),
                        "y_index": ("y", [i for i in range(data.y.shape[0])]),
                    }
                ).swap_dims({"x": "x_index", "y": "y_index"})
            )

        self.datasets = datasets
        if len(datasets) == 0:
            raise FileNotFoundError

        print("Concatenating")
        DS = xr.concat(datasets, dim="time").sortby("time")
        self.z_i = xr.concat(BLH, dim="time").sortby("time")

        X = data.x.values  # Use x and y values from the last read dataset
        Y = data.y.values
        DS = DS.assign_coords({"x": ("x_index", X), "y": ("y_index", Y)})

        kept_times = DS.sel(time=slice(starttime, endtime)).time.values
        filtered_times = DS.sel(time=slice(None, starttime)).time.values

        print(
            "A total of "
            + str(len(DS.sel(time=slice(starttime, endtime)).time.values))
            + " are kept"
        )
        print("Kept times", str(kept_times))
        print("Filtered times", str(filtered_times))

        DS = DS.sel(time=slice(starttime, endtime))
        dt = kept_times[1:] - kept_times[:-1]

        self.dt = dt

        # Take care of the length of the first dataset
        if len(filtered_times) == 0:
            print("No datasets are filtered")
            print("Assuming the first dataset is as long as the second")
            dt = np.insert(dt, 0, dt[0])
            total_time = np.sum(dt)
        else:
            print(str(len(filtered_times)) + " datasets are filtered")
            dt = np.insert(dt, 0, kept_times[0] - filtered_times[-1])
            total_time = np.sum(dt)
        weights = dt / total_time
        DS = DS.assign(weights=("time", weights))

        print("Weights", weights)
        print("Total averaging time:", total_time)
        print("Dataset lengths", dt)

        self.DS = DS

        nx = DS.x.size
        nelx = nx / lx1  # Number of elements

        print("Averaging in time")
        DS_weighted = DS.weighted(DS.weights)
        self.DS_weighted = DS_weighted
        DS_averaged = DS_weighted.mean("time")
        DS_averaged = (
            DS_averaged.swap_dims({"x_index": "x", "y_index": "y"})
            .drop(["x_index", "y_index"])
            .drop_vars("weights")
        )
        self.DS_averaged = DS_averaged

        DS_integral = xr.Dataset(coords=DS_averaged.y.coords)

        for key in DS_averaged.data_vars:
            # if key[0] == "s":
            print(key)
            integral = np.zeros(DS_averaged.y.size)
            offset = 0
            for _ in range(int(nelx)):
                ind = np.arange(offset, offset + lx1)
                a = DS_averaged.x[offset]
                b = DS_averaged.x[offset + lx1 - 1]

                for j in range(DS_averaged.y.size):
                    Slice = DS_averaged[key].isel(x=ind, y=j).data[0]

                    # This selects each point in j for a given x
                    integral[j] += gll_int(Slice, a, b)
                offset += lx1
            DS_integral[key] = (("y"), integral)
            # This integrates from a to b using gll points
        self.integral = DS_integral / (DS_averaged.x.max() - DS_averaged.x.min())

        self.integral = self.integral.assign_attrs(n=n)

        # self.compute_interpolants()  # Compute Largange polynomials
        # # I think the lines below here compute the derivative of the mean velocity at the
        # # top and the bottom, and then average to find tau_w and utau. For ABL only the
        # # bottom is needed, but I don't think the top is a problem (should be zero anyways)
        # dudyb = np.poly1d(self.u_polys[0]).deriv()(self.y[0])
        # dudyt = np.abs(np.poly1d(self.u_polys[-1]).deriv()(self.y[-1]))
        # dudy = 0.5 * (dudyb + dudyt)
        # self.tau_w = nu * dudy
        # self.utau = np.sqrt(self.tau_w)
        # self.retau = self.utau / nu * 0.5 * (self.y[-1] - self.y[0])

        # self.yplus = self.y * self.utau / self.nu

    def save(self, name):
        self.integral.to_netcdf(name)

    def save_z_i(self, name):
        self.z_i.to_netcdf(name)

    def compute_interpolants(self):
        from scipy.interpolate import lagrange

        lx1 = self.lx1  # Number of gll points per element

        nely = int(self.y.size / lx1)  # Number of elements in y
        offset = 0

        u = []
        v = []
        w = []
        uu = []
        vv = []
        ww = []
        uv = []
        uw = []
        vw = []
        if self.nutstats:
            nutotdudy = []
            nutot = []

        for _ in range(nely):
            # This block interpolates to a lagrangian polynomial
            ind = np.arange(offset, offset + lx1)
            p = lagrange(self.y[ind], self.u[ind]).coeffs
            u.append(p)
            p = lagrange(self.y[ind], self.v[ind]).coeffs
            v.append(p)
            p = lagrange(self.y[ind], self.w[ind]).coeffs
            w.append(p)
            p = lagrange(self.y[ind], self.uu[ind]).coeffs
            uu.append(p)
            p = lagrange(self.y[ind], self.vv[ind]).coeffs
            vv.append(p)
            p = lagrange(self.y[ind], self.ww[ind]).coeffs
            ww.append(p)
            p = lagrange(self.y[ind], self.uv[ind]).coeffs
            uv.append(p)
            p = lagrange(self.y[ind], self.uw[ind]).coeffs
            uw.append(p)
            p = lagrange(self.y[ind], self.vw[ind]).coeffs
            vw.append(p)
            if self.nutstats:
                p = lagrange(self.y[ind], self.nutotdudy[ind]).coeffs
                nutotdudy.append(p)
                p = lagrange(self.y[ind], self.nutot[ind]).coeffs
                nutot.append(p)
            offset += lx1

        self.u_polys = np.array(u)
        self.v_polys = np.array(v)
        self.w_polys = np.array(w)
        self.uu_polys = np.array(uu)
        self.vv_polys = np.array(vv)
        self.ww_polys = np.array(ww)
        self.uv_polys = np.array(uv)
        self.uw_polys = np.array(uw)
        self.vw_polys = np.array(vw)
        if self.nutstats:
            self.nutotdudy_polys = np.array(nutotdudy)

    #        self.nutot_polys = np.array(nutot)
