"""CPU review of round 2. Uses the archived NPZ accumulators and split files only."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.dl_data.block_split import split_paths_by_manifest
from phase10_vector_shear import TAGS, HOURS, HEIGHTS, PAIRS

OLD = ROOT/"results/phase10/20261230T070756Z"
RUN = OLD.parent/"round2_20261230T095638Z"
D1 = RUN/"d1"


def check_folds():
    index = pd.date_range("2020-07-01", periods=744, freq="h")
    files = pd.date_range(index[0], periods=4464, freq="10min").strftime("f_myj_%Y%m%dT%H%M%S.npz")
    weather = pd.read_csv(OLD/"weather_hourly.csv", parse_dates=["utc"])
    matches = pd.read_csv(D1/"matches_with_ids.csv", parse_dates=["utc", "control"])
    assert matches.match_id.is_unique and matches.matched.equals(matches.control.notna())
    support = pd.read_csv(RUN/"feasibility/fold_hours.csv", parse_dates=["utc"])
    biases = pd.read_csv(D1/"fold_b1_bias.csv")
    rows, held = [], []
    for fold in range(1, 5):
        folder = D1/f"folds/fold{fold}"
        manifest = folder/"split.json"
        info = json.loads(manifest.read_text())
        norm = json.loads((folder/"normalize_config.json").read_text())
        paths, unknown = split_paths_by_manifest(files, manifest)
        assert not unknown
        role = pd.Series("excluded", index=index)
        times = {}
        for kind in paths:
            times[kind] = pd.to_datetime(info["hours"][kind])
            role.loc[times[kind]] = kind
            # Exercise real partition logic before DatasetWindCanvas filters minutes.
            assert list(index[index.isin(times[kind])]) == list(times[kind])
            assert len(paths[kind]) == 6*len(times[kind])
            assert paths[kind][::6] == list(times[kind].strftime("f_myj_%Y%m%dT%H%M%S.npz"))
        assert list(index[role=="excluded"]) == list(pd.to_datetime(info["excluded_hours"]))
        held.extend(times["test"])
        for k in ("fine","coarse"):
            assert norm[k]["myj"]["n_samples"] == len(times["train"])
        assert norm["train_blocks"] == [x for x in info["blocks"] if x["split"]=="train"]
        gaps = [abs(times[a].to_numpy()[:,None]-times[b].to_numpy()).min()/np.timedelta64(1,"h")
                for a,b in [("train","test"),("valid","test"),("train","valid")]]
        assert min(gaps)>24
        for km, tag in TAGS.items():
            base = pd.concat([pd.read_csv(p/f"budget_hourly_{tag}.csv", parse_dates=["utc"])
                              for p in (OLD/"B1/train", RUN/"b0")])
            train = base[base.utc.isin(times["train"])]
            assert not train.duplicated(["utc","agl_m"]).any()
            assert len(train)==len(times["train"])*8 and (train.n==11880).all()
            means = train.groupby("agl_m")[["base_mean_err_u","base_mean_err_v"]].mean()
            actual = biases[(biases.km==km)&(biases.fold==fold)].set_index("agl_m")
            np.testing.assert_allclose(means, actual.loc[means.index,["mu_u","mu_v"]], atol=1e-10)
        for source, g in weather.groupby("source"):
            g = g.set_index("utc").loc[index]
            angle = np.angle(g.u100 + 1j*g.v100, deg=True)
            weak = g.V100.lt(2)
            valid = role.eq(role.shift(3)) & ~weak & ~weak.shift(3,fill_value=True)
            turn = pd.Series(abs((angle-np.roll(angle,3)+180)%360-180),index=index).where(valid)
            limit = turn[role=="train"].quantile(.75)
            labels = pd.read_csv(D1/f"fold{fold}_{source}_weather_R.csv",parse_dates=["utc"]).set_index("utc")
            np.testing.assert_array_equal(labels.index,index)
            np.testing.assert_array_equal(labels.role,role)
            np.testing.assert_allclose(labels.R_fold,turn,equal_nan=True,atol=1e-9)
            np.testing.assert_allclose(labels.threshold_fold,limit,atol=1e-9)
            np.testing.assert_array_equal(labels.group_fold.fillna("NA"),
                                          np.where(valid,np.where(turn>=limit,"high_turn","usual"),"NA"))
            sub = support[(support.fold==fold)&(support.source==source)].set_index("utc").loc[index]
            np.testing.assert_array_equal(sub.role,role)
            test = sub.loc[times["test"]]
            exposed = test.index[(test.vector_far==True)&(test.speed_far==False)]
            controls = g.loc[test.index[(test.vector_far==False)&(test.speed_far==False)]]
            for scope in ["fold","day"]:
                m = matches[(matches.source==source)&(matches.fold==fold)&(matches.scope==scope)]
                np.testing.assert_array_equal(m.utc,exposed)
                for x in m.itertuples():
                    diff = abs(controls.V100-g.at[x.utc,"V100"])
                    ok = (controls.daynight==g.at[x.utc,"daynight"]) & (diff<=1)
                    if scope=="day":
                        ok &= controls.index.normalize()==x.utc.normalize()
                    if not ok.any():
                        assert not x.matched
                    else:
                        assert x.control==diff[ok].idxmin()
                        np.testing.assert_allclose(x.gap,diff[x.control],atol=1e-10)
                        assert x.control_weight==(m.control==x.control).sum()
                paired = m[m.matched]
                rows.append(dict(fold=fold, source=source, scope=scope, min_gap_h=min(gaps),
                                 excluded_files_per_scheme=6*len(info["excluded_hours"]),
                                 R_limit=limit, test_high=int((turn[role=="test"]>=limit).sum()),
                                 test_valid=int(turn[role=="test"].count()), candidates=len(m),
                                 pairs=len(paired), unique_controls=paired.control.nunique(),
                                 days=paired.utc.dt.day.nunique(),
                                 pairs_without_end=int(((paired.utc.dt.day<30)&(paired.control.dt.day<30)).sum())))
    np.testing.assert_array_equal(pd.DatetimeIndex(held),index[72:])
    return pd.DataFrame(rows)


def profiles(uv, shear):
    """All levels share one full mask. Recover cosine of adjacent *error* vectors."""
    assert (uv[...,0]==11880).all() and (shear[...,0]==11880).all()
    e, s = [np.sqrt(x[...,1].sum(0)/x[...,0].sum(0)) for x in (uv, shear)]
    dz = np.diff(HEIGHTS)
    rho = (e[:-1]**2+e[1:]**2-(s*dz)**2)/(2*e[:-1]*e[1:])
    assert (abs(rho)<=1+1e-6).all()
    return e,s,rho


def vertical():
    layers, bands = [], []
    reported = pd.read_csv(RUN/"validation/shear_baselines.csv").set_index(["km","seed","window"])
    windows = dict(A=slice(0,96),B=slice(96,None),AB=slice(None),
                   Jul30=slice(96,120),Jul31=slice(120,None))
    b2 = pd.read_csv(OLD/"b2_shear_hourly.csv")
    for km,tag in TAGS.items():
        b2_wide = b2[b2.km==km].pivot(index="utc",columns="layer_pair",values=["n","sse_shear"])
        np.testing.assert_array_equal(b2_wide.index, HOURS)
        np.testing.assert_array_equal(b2_wide["n"].loc[:,PAIRS], 11880)
        b2_se = b2_wide["sse_shear"].loc[:,PAIRS].to_numpy()/11880
        with np.load(RUN/f"b0/{tag}_perhour.npz",allow_pickle=False) as z:
            np.testing.assert_array_equal(z["hours"],HOURS)
            base, sh0 = z["acc_y0"], z["acc_sh_y0"]
            for seed,suf in [(78269,""),(78270,"_s2")]:
                with np.load(OLD/f"B/main{suf}/{tag}{suf}_perhour.npz", allow_pickle=False) as f:
                    np.testing.assert_array_equal(f["hours"],HOURS)
                    np.testing.assert_allclose(f["acc_y0"],base,rtol=1e-6,atol=1e-9)
                    model, sh = f["acc_agl"], f["acc_sh"]
                    if not suf:
                        for k in ("acc_y0","acc_agl","acc_sh"):
                            np.testing.assert_array_equal(f[k],z[k])
                for win,sl in windows.items():
                    e0,s0,r0 = profiles(base[sl,1:9,0],sh0[sl,1:8,0])
                    e,s,r = profiles(model[sl,1:9,0],sh[sl,1:8,0])
                    key=dict(km=km,seed=seed,window=win)
                    gain=100*(1-e/e0)
                    # Algebraic diagnostic, not realizable model scores.
                    fixed = np.sqrt((e[1:]-e[:-1])**2 + 2*e[1:]*e[:-1]*(1-r0))/np.diff(HEIGHTS)
                    for j,pair in enumerate(PAIRS):
                        layers.append(dict(**key,pair=pair,lower_uv_gain=gain[j],upper_uv_gain=gain[j+1],
                                           B0_shear=s0[j],model_shear=s[j],shear_gain=100*(1-s[j]/s0[j]),
                                           B0_error_cos=r0[j],model_error_cos=r[j],
                                           fixed_B0_cos_gain=100*(1-fixed[j]/s0[j])))
                    for name,a in [("30-500",slice(None)),("30-100",slice(0,3)),("100-500",slice(3,7))]:
                        b0,m=[np.sqrt(np.mean(x[a]**2)) for x in (s0,s)]
                        if name=="30-500" and win in ("A","B","AB"):
                            row=reported.loc[km,seed,win]
                            np.testing.assert_allclose([b0,m],[row.shear_B0,row.shear_model],atol=1e-12)
                        b2_rmse = np.sqrt(b2_se[sl,a].mean())
                        bands.append(dict(**key,band=name,B0_shear=b0,model_shear=m,gain_pct=100*(1-m/b0),
                                          B2_shear=b2_rmse,gain_vs_B2_pct=100*(1-m/b2_rmse)))
    return pd.DataFrame(layers),pd.DataFrame(bands)


def plot(layers,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,5.3),sharey=True)
    fig.subplots_adjust(left=.12,right=.97,bottom=.21,top=.75,wspace=.17)
    ink="#17354e"
    fig.text(.05,.925,"Wind improves at each level, yet shear errors grow aloft",weight="bold",fontsize=15,color=ink)
    fig.text(.05,.86,"Shenzhen   /   30–31 July 2020 UTC   /   RMSE reduction vs same-level interpolation (%)",color=ink)
    for ax,km in zip(axes,[9,27]):
        ax.axvline(0,color=ink,lw=1)
        ax.axhspan(2.5,6.5,color="#edf3f7")
        ax.grid(axis="x",alpha=.22)
        for seed,shift,marker in [(78269,.10,"o"),(78270,-.10,"^")]:
            x=layers[(layers.km==km)&(layers.window=="B")&(layers.seed==seed)]
            y=np.arange(7)+shift
            ax.scatter(x.shear_gain,y,color="#ba4816",marker=marker,s=42)
            ax.scatter(x.lower_uv_gain,y,color="#006b9f",marker=marker,s=42)
        ax.set(yticks=range(7),yticklabels=PAIRS, xlim=(-11,13),ylim=(-.5,6.5))
        ax.set_title(f"{km} to 1 km",color=ink,weight="bold")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,colors=ink)
    axes[0].set_ylabel("Adjacent heights (m AGL)")
    fig.text(.05,.098,"Horizontal wind at lower endpoint",color="#006b9f",weight="bold")
    fig.text(.46,.098,"Vector shear",color="#ba4816",weight="bold")
    fig.text(.68,.098,"●  78269      ▲  78270",color=ink)
    fig.text(.05,.032,"Negative = higher error. Shading marks 100–500 m pairs. All eight wind levels are tabulated in layers.csv.",color=ink,fontsize=9)
    fig.savefig(out/"wind_shear.png",dpi=165)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    out=p.parse_args().out
    files=json.loads((RUN/"manifest.json").read_text())["files"]
    missing=[]
    for entry in files:
        path=ROOT/entry["path"]
        if not path.is_file():
            if path.suffix!=".log":
                raise FileNotFoundError(path)
            missing.append(entry["path"])
            continue
        if hashlib.sha256(path.read_bytes()).hexdigest()!=entry["sha256"]:
            raise ValueError(path)
    folds=check_folds()
    layers,bands=vertical()
    out.mkdir(parents=True,exist_ok=False)
    (out/"missing_logs.txt").write_text("".join(f"{name}\n" for name in missing))
    for name,table in [("fold_audit",folds),("layers",layers),("bands",bands)]:
        table.to_csv(out/f"{name}.csv",index=False)
    plot(layers,out)
    print(f"Matched {len(files)-len(missing)}/{len(files)} file hashes. Absent logs: {len(missing)}.")


if __name__=="__main__":
    main()
