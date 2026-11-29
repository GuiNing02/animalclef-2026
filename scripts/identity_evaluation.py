"""Fit pair calibration, choose thresholds on disjoint identities, and score outer queries."""

import argparse
import itertools
import warnings
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    adjusted_mutual_info_score, adjusted_rand_score, average_precision_score, brier_score_loss,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from global_embeddings import DEFAULT_CONFIG, BENCHMARK_ROOT, config, load_json, read_dataset, store_json


GEOMETRIES = ("none", "affine", "homography")
THRESHOLDS = (.25, .40, .55, .70, .80, .85, .90, .95)
GLOBAL_WEIGHTS = (0., .25, .50, .75)
STRATEGIES = ("average", "complete", "chinese_whispers")


def split_frames(options, seed, dataset):
    folder = BENCHMARK_ROOT/"splits"/options["name"]/f"seed_{seed}"/dataset
    return {
        portion: (
            pd.read_csv(folder/portion/"images.csv", keep_default_na=False),
            pd.read_csv(folder/portion/"pairs.csv", keep_default_na=False),
            pd.read_csv(folder/portion/"retrieval_top50.csv", keep_default_na=False),
        )
        for portion in ("fit", "calib", "holdout")
    }


def stats_table(options, dataset, variant, method):
    directory = BENCHMARK_ROOT/"pair_benchmark"/options["name"]/dataset/variant/method
    files = sorted(directory.glob("part_*.csv.gz"))
    if not files:
        return None
    records = [pd.read_csv(file) for file in files]
    table = pd.concat(records, ignore_index=True)
    if table.duplicated(["a","b","cap"]).any():
        raise ValueError(f"Overlapping match shards: {directory}")
    return table


def feature_vector(pairs, geometry):
    if geometry == "dino":
        cosine = pairs.cosine.to_numpy(dtype=np.float64)
        return cosine[:,None], cosine
    confidence = pairs.mean_confidence.to_numpy()
    columns = [
        np.log1p(pairs.matches.to_numpy()), confidence, pairs.median_confidence.to_numpy(),
        pairs.match_ratio.to_numpy(), pairs.raw_coverage_a.to_numpy(), pairs.raw_coverage_b.to_numpy(),
    ]
    if geometry == "none":
        scalar = columns[0] * confidence * (0.5 + 0.5*np.sqrt(pairs.match_ratio.to_numpy()))
    else:
        inliers = pairs[f"{geometry}_inliers"].to_numpy()
        fraction = pairs[f"{geometry}_inlier_ratio"].to_numpy()
        error = pairs[f"{geometry}_error"].fillna(8.0).clip(0,8).to_numpy()
        coverage_a = pairs[f"{geometry}_coverage_a"].to_numpy()
        coverage_b = pairs[f"{geometry}_coverage_b"].to_numpy()
        columns.extend([np.log1p(inliers), fraction, error, coverage_a, coverage_b])
        scalar = np.log1p(inliers)*confidence*(.5+.5*fraction)/(1.+error/10.)
    return np.stack(columns, axis=1), scalar


def fit_calibration(pairs, geometry, mode):
    fit = pairs[pairs.pair_sample.ne("")]
    x, scalar = feature_vector(fit, geometry)
    y = fit.same_id.to_numpy()
    if len(np.unique(y)) < 2:
        raise ValueError("Calibration model needs positive and negative fit pairs")
    if mode == "logistic":
        scaler = StandardScaler().fit(x)
        model = LogisticRegression(random_state=0, max_iter=300).fit(scaler.transform(x), y)
        payload = {"center": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                   "coef": model.coef_[0].tolist(), "intercept": float(model.intercept_[0])}

        def predict(pairs, dense_cosine=None):
            encoded = dense_cosine.reshape(-1,1) if dense_cosine is not None else feature_vector(pairs, geometry)[0]
            return model.predict_proba(scaler.transform(encoded))[:,1]
    else:
        model = IsotonicRegression(out_of_bounds="clip").fit(scalar, y)
        payload = {"x": model.X_thresholds_.tolist(), "y": model.y_thresholds_.tolist()}

        def predict(pairs, dense_cosine=None):
            encoded = dense_cosine.ravel() if dense_cosine is not None else feature_vector(pairs, geometry)[1]
            return model.predict(encoded)

    return predict, {"method": mode, "geometry": geometry, "fit_pairs": len(y),
                     "fit_positives": int(y.sum()), "parameters": payload}


def world(images, pairs, unit):
    indices = images.image_index.to_numpy()
    lookup = pd.Series(np.arange(len(images)), index=indices)
    gallery = images.role.eq("gallery").to_numpy()
    query = images.role.eq("query").to_numpy()
    known = images.known.to_numpy(dtype=bool)
    identities = images.identity.to_numpy()
    cosine = np.clip(unit[indices] @ unit[indices].T, -1, 1)
    graph = pairs.graph_candidate.to_numpy(dtype=bool)
    return {
        "indices": indices, "gallery": gallery, "query": query, "known": known, "identity": identities,
        "a": pairs.a.map(lookup).to_numpy(), "b": pairs.b.map(lookup).to_numpy(), "graph": graph, "cosine": cosine,
    }


def local_matrix(problem, probability):
    matrix = np.zeros_like(problem["cosine"], dtype=np.float64)
    mask = problem["graph"]
    a, b = problem["a"][mask], problem["b"][mask]
    matrix[a,b] = matrix[b,a] = probability[mask]
    return matrix


def anchor_references(matrix, problem):
    gallery = np.flatnonzero(problem["gallery"])
    identity = problem["identity"][gallery]
    output = matrix.copy()
    output[np.ix_(gallery,gallery)] = identity[:,None] == identity[None,:]
    np.fill_diagonal(output, 1.)
    return output


def chinese_whispers(matrix, threshold, seed=19):
    links = matrix >= threshold
    np.fill_diagonal(links, False)
    nodes = [np.flatnonzero(row) for row in links]
    weights = [matrix[index, n] for index,n in enumerate(nodes)]
    labels = np.arange(len(matrix))
    rng = np.random.default_rng(seed)
    for _ in range(12):
        changed = False
        for node in rng.permutation(len(labels)):
            neighbor = nodes[node]
            if len(neighbor):
                classes, slots = np.unique(labels[neighbor], return_inverse=True)
                strongest = classes[np.argmax(np.bincount(slots, weights=weights[node]))]
                if labels[node] != strongest:
                    labels[node] = strongest
                    changed = True
        if not changed:
            break
    return labels


def cluster_predictions(matrix, strategy, threshold, prepared=None):
    if len(matrix) < 2:
        return np.arange(len(matrix))
    if strategy == "chinese_whispers":
        return chinese_whispers(matrix, threshold)
    if prepared is None:
        prepared = linkage(squareform(np.clip(1-matrix, 0, 1), checks=False), method=strategy)
    return fcluster(prepared, t=1-threshold + 1e-12, criterion="distance")


def anchored_labels(labels, problem, scores):
    result = np.array(["group_"+str(n) for n in labels], dtype=object)
    gallery = problem["gallery"]
    identity = problem["identity"]
    for cluster in np.unique(labels[gallery]):
        members = labels == cluster
        anchors = np.flatnonzero(members & gallery)
        queries = np.flatnonzero(members & problem["query"])
        if len(queries):
            for query in queries:
                # Gallery identities are known to the system. Query truth is unused.
                strongest = anchors[np.argmax(scores[query,anchors])]
                result[query] = f"reference_{identity[strongest]}"
    return result


def pair_metrics(pairs, probability, threshold):
    used = pairs.pair_sample.ne("").to_numpy()
    y = pairs.same_id.to_numpy()[used]
    probability = probability[used]
    pred = probability >= threshold
    both_classes = len(np.unique(y)) == 2
    return {
        "pairs": len(y), "positives": int(y.sum()),
        "roc_auc": float(roc_auc_score(y, probability)) if both_classes else None,
        "pr_auc_average_precision": float(average_precision_score(y, probability)) if both_classes else None,
        "precision": float(precision_score(y,pred,zero_division=0)),
        "recall": float(recall_score(y,pred,zero_division=0)),
        "brier": float(brier_score_loss(y,probability)),
    }


def cluster_metrics(identity, predicted):
    if len(identity) < 2:
        return {"images": len(identity), "ari": None, "ami": None, "clusters": len(set(predicted)),
                "false_merge_pairs": None, "false_split_pairs": None}
    frequency = pd.DataFrame({"identity":identity,"predicted":predicted}).value_counts()
    pred_count = pd.Series(predicted).value_counts().to_numpy(dtype=np.int64)
    actual_count = pd.Series(identity).value_counts().to_numpy(dtype=np.int64)
    count = frequency.to_numpy(dtype=np.int64)
    shared = int(np.sum(count*(count-1)//2))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The number of unique classes is greater than 50%.*", category=UserWarning)
        ari = float(adjusted_rand_score(identity,predicted))
        ami = float(adjusted_mutual_info_score(identity,predicted))
    return {
        "images":len(identity), "ari":ari,
        "ami":ami, "clusters":len(pred_count),
        "false_merge_pairs":int(np.sum(pred_count*(pred_count-1)//2)-shared),
        "false_split_pairs":int(np.sum(actual_count*(actual_count-1)//2)-shared),
    }


def select_cut(matrix, problem):
    matrix = anchor_references(matrix, problem)
    condensed = squareform(np.clip(1-matrix, 0, 1), checks=False)
    mask = problem["query"]
    trials = []
    for method in STRATEGIES:
        prepared = linkage(condensed, method=method) if method != "chinese_whispers" else None
        for threshold in THRESHOLDS:
            labels = cluster_predictions(matrix, method, threshold, prepared)
            predicted = anchored_labels(labels, problem, matrix)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="The number of unique classes is greater than 50%.*", category=UserWarning)
                ari = adjusted_rand_score(problem["identity"][mask], predicted[mask])
            trials.append({"clustering":method, "threshold":threshold, "calibration_ari":float(ari)})
    return max(trials, key=lambda row: row["calibration_ari"]), trials


def cosine_probability(pairs, dense_cosine=None):
    values = pairs.cosine.to_numpy() if dense_cosine is None else dense_cosine.ravel()
    return (values + 1) / 2


def predict_outer(matrix, problem, choice):
    matrix = anchor_references(matrix, problem)
    labels = cluster_predictions(matrix, choice["clustering"], choice["threshold"])
    prediction = anchored_labels(labels, problem, matrix)
    masks = {
        "mixed_query":problem["query"],
        "known_query":problem["query"] & problem["known"],
        "unknown_query":problem["query"] & ~problem["known"],
    }
    return {
        name:cluster_metrics(problem["identity"][mask],prediction[mask]) for name,mask in masks.items()
    }, prediction


def retrieval(images, rankings, rerank_score=None):
    if not len(rankings):
        return {"known_queries":0,"top1":None,"top5":None}
    image = images.set_index("image_index")
    table = rankings.copy()
    table["correct"] = table["query"].map(image.identity).eq(table.gallery.map(image.identity))
    table["known"] = table["query"].map(image.known)
    table = table[table.known]
    if rerank_score is not None:
        table = table[table.locally_sampled].copy()
        choices = [tuple(sorted(pair)) for pair in zip(table["query"],table.gallery)]
        local = np.array([rerank_score.get(pair,np.nan) for pair in choices])
        if not np.isfinite(local).all():
            raise ValueError("Missing local rerank candidate")
        table["score"] = (table.cosine.to_numpy()+1)*.25 + local*.5
        table = table.sort_values(["query","score","rank"],ascending=[True,False,True])
        table["rank"] = table.groupby("query").cumcount()+1
    count = table["query"].nunique()
    summary = {"known_queries":int(count), "hit_format":"at least one same-identity gallery photo"}
    for k in (1,5):
        hits = table[table["rank"].le(k)].groupby("query").correct.any().sum()
        summary[f"top{k}"] = int(hits)/count if count else None
    return summary


def pose_results(pairs, probability, dataset):
    sampled = pairs.pair_sample.ne("")
    a,b = pairs.orientation_a, pairs.orientation_b
    if dataset == "LynxID2025":
        left_right = a.isin(["left","right"]) & b.isin(["left","right"])
        subsets = {"same_left_or_right":left_right & a.eq(b), "cross_left_right":left_right & a.ne(b)}
    elif dataset == "SalamanderID2025":
        side_a,side_b = a.isin(["right","left"]),b.isin(["right","left"])
        subsets = {"top_top":a.eq("top") & b.eq("top"), "side_side":side_a & side_b,
                   "top_side":(a.eq("top") & side_b) | (b.eq("top") & side_a)}
    else:
        return {}
    output = {}
    for name, mask in subsets.items():
        chosen = (mask & sampled).to_numpy()
        target = pairs.same_id.to_numpy()[chosen]
        score = probability[chosen]
        output[name] = {
            "n":len(target),"positive_n":int(target.sum()),
            "positive_mean_probability":float(score[target].mean()) if target.any() else None,
            "roc_auc":float(roc_auc_score(target,score)) if len(np.unique(target))==2 else None,
        }
    return output


def attach_statistics(pairs, stats):
    result = pairs.merge(stats.drop(columns="cap"), on=["a","b"], how="left", validate="one_to_one")
    if result.matches.isna().any() or len(result)!=len(pairs):
        return None
    return result


def evaluate_species(options, dataset, seed, unit, variants=("raw",), dino_only=False):
    roles = split_frames(options, seed, dataset)
    views = {role:world(images,pairs,unit) for role,(images,pairs,_) in roles.items() if role!="fit"}
    fit = roles["fit"][1]
    tune = roles["calib"][1]
    outer = roles["holdout"][1]
    tune_view, outer_view = views["calib"], views["holdout"]
    outer_images, _, outer_ranking = roles["holdout"]
    started = perf_counter()

    dino = {}
    trial_records = []
    cache_calibrations = []
    for mode in ("cosine","logistic","isotonic"):
        if mode == "cosine":
            predictor, params = cosine_probability, {"method":"rescaled cosine", "formula":"(cosine + 1) / 2"}
        else:
            predictor, params = fit_calibration(fit, "dino", mode)
        validation = predictor(None,tune_view["cosine"]).reshape(tune_view["cosine"].shape)
        selected, trials = select_cut(validation,tune_view)
        dino[mode] = (selected,predictor,validation,params)
        trial_records.extend({"model":"dinov2","calibrator":mode,**row} for row in trials)
    dino_mode = max(dino,key=lambda mode:dino[mode][0]["calibration_ari"])
    dino_choice, dino_predict, tune_global, dino_params = dino[dino_mode]
    outer_global = dino_predict(None,outer_view["cosine"]).reshape(outer_view["cosine"].shape)
    dino_metrics, dino_clusters = predict_outer(outer_global,outer_view,dino_choice)
    validations = {
        mode: pair_metrics(tune,predictor(tune),choice["threshold"]) for mode,(choice,predictor,_,_) in dino.items()
    }
    predictions = {"dinov2":dino_clusters}
    outer_probabilities = {"dinov2":dino_predict(outer)}
    selected_results = {"dinov2":{
        **dino_choice,"calibrator":dino_mode,"calibration_validation_pair_metrics":validations,
        "pair_metrics":pair_metrics(outer,dino_predict(outer),dino_choice["threshold"]),
        "scores":dino_metrics,"parameters":dino_params,"known_retrieval":retrieval(outer_images,outer_ranking),
    }}
    candidates = {}
    local_tables = {}
    unavailable = []
    if not dino_only:
        for method in options["local_methods"]:
            for variant in variants:
                table = stats_table(options,dataset,variant,method)
                if table is None:
                    unavailable.append(f"{method}/{variant}: no complete match table")
                    continue
                local_tables[(method, variant)] = table
                for cap in options["keypoint_caps"]:
                    stats = table[table.cap.eq(cap)]
                    p_fit,p_tune,p_outer = (attach_statistics(pairs,stats) for pairs in (fit,tune,outer))
                    if any(p is None for p in (p_fit,p_tune,p_outer)):
                        unavailable.append(f"{method}/{variant}/{cap}: match rows incomplete")
                        continue
                    for geometry in GEOMETRIES:
                        for calibration in ("logistic","isotonic"):
                            predictor, params = fit_calibration(p_fit,geometry,calibration)
                            tune_prob = predictor(p_tune)
                            tune_local = local_matrix(tune_view,tune_prob)
                            case = (method,variant,cap,geometry,calibration)
                            for alpha in GLOBAL_WEIGHTS:
                                matrix = alpha*tune_global + (1-alpha)*tune_local
                                choice, trials = select_cut(matrix,tune_view)
                                info={"method":method,"variant":variant,"keypoint_cap":cap,"geometry":geometry,
                                      "calibrator":calibration,"global_weight":alpha}
                                trial_records.extend({**info,**row} for row in trials)
                                cache_calibrations.append({
                                    **info,**choice,
                                    "threshold_validation_pairs":pair_metrics(
                                        p_tune,alpha*dino_predict(p_tune)+(1-alpha)*tune_prob,choice["threshold"]
                                    ),
                                })
                                candidates[(*case,alpha)] = (choice, predictor, params, info)

    groups = {
        "best_fusion": [k for k in candidates if k[-1]>0],
    }
    for method in options["local_methods"]:
        keys = [k for k in candidates if k[0]==method and k[-1]==0]
        groups[method] = [k for k in keys if k[1]=="raw"]
        for geometry in GEOMETRIES:
            groups[f"{method}/geometry/{geometry}"] = [k for k in groups[method] if k[3]==geometry]
        for cap in options["keypoint_caps"]:
            groups[f"{method}/cap/{cap}"] = [k for k in groups[method] if k[2]==cap]
        for mode in ("logistic","isotonic"):
            groups[f"{method}/calibrator/{mode}"] = [k for k in groups[method] if k[4]==mode]
        for variant in variants:
            if variant!="raw":
                groups[f"{method}/region/{variant}"] = [k for k in keys if k[1]==variant]

    selected_cases = {}
    for name,eligible in groups.items():
        if not eligible:
            continue
        best=max(eligible,key=lambda k:candidates[k][0]["calibration_ari"])
        choice,predictor,params,info = candidates[best]
        method,variant,cap,geometry,calibration,alpha = best
        stats=local_tables[(method,variant)]
        merged=attach_statistics(outer,stats[stats.cap.eq(cap)])
        probabilities=predictor(merged)
        fused=alpha*dino_predict(outer)+(1-alpha)*probabilities
        matrix=alpha*outer_global+(1-alpha)*local_matrix(outer_view, probabilities)
        result,prediction=predict_outer(matrix,outer_view,choice)
        predictions[name]=prediction
        outer_probabilities[name]=fused
        selected_cases[name]=best
        outcome = {
            **info,**choice,"scores":result,"pair_metrics":pair_metrics(outer,fused,choice["threshold"]),
            "parameters":params,"view_slices":pose_results(outer,fused,dataset),
        }
        if name in ("aliked","disk") and dataset in ("LynxID2025","SeaTurtleID2022"):
            baseline = retrieval(outer_images,outer_ranking[outer_ranking.locally_sampled])
            lookup = {(a,b):p for a,b,p in zip(outer.a,outer.b,probabilities)}
            outcome["top50_rerank"] = {
                "dino_same_queries":baseline,
                "local_rerank":retrieval(outer_images,outer_ranking,lookup),
            }
        selected_results[name]=outcome

    methods = [name for name in options["local_methods"] if name in selected_cases]
    if len(methods)>=2:
        matrices = {}
        for name in methods:
            key = selected_cases[name]
            _, predictor, _, _ = candidates[key]
            method,variant,cap = key[:3]
            table = local_tables[(method,variant)]
            merged = attach_statistics(tune,table[table.cap.eq(cap)])
            matrices[name] = local_matrix(tune_view,predictor(merged))
        ensembles = []
        for width in range(2,len(methods)+1):
            for members in itertools.combinations(methods,width):
                local = sum(matrices[name] for name in members)/width
                for alpha in GLOBAL_WEIGHTS:
                    choice,trials = select_cut(alpha*tune_global+(1-alpha)*local,tune_view)
                    weights = {"dinov2":alpha, **{name:(1-alpha)/width for name in members}}
                    trial_records.extend({"model":"ensemble","members":"+".join(members),
                                          "global_weight":alpha,**row} for row in trials)
                    ensembles.append((choice,members,weights))
        choice,members,weights=max(ensembles,key=lambda row:row[0]["calibration_ari"])
        probability=weights["dinov2"]*outer_probabilities["dinov2"]
        matrix=weights["dinov2"]*outer_global
        for name in members:
            probability += weights[name]*outer_probabilities[name]
            matrix += weights[name]*local_matrix(outer_view,outer_probabilities[name])
        scores,predictions["best_ensemble"]=predict_outer(matrix,outer_view,choice)
        outer_probabilities["best_ensemble"]=probability
        selected_results["best_ensemble"]={
            **choice,"weights":weights,"component_runs":list(members),"scores":scores,
            "pair_metrics":pair_metrics(outer,probability,choice["threshold"]),
        }

    # A deploying choice is selected exclusively by threshold-validation ARI.
    eligible = ["dinov2","best_fusion","best_ensemble",*options["local_methods"]]
    eligible.extend(name for name in selected_results if "/region/" in name)
    best_name=max((name for name in eligible if name in selected_results),
                  key=lambda name:selected_results[name]["calibration_ari"])
    suite = "global" if dino_only else "full" if len(variants)>1 else "raw"
    base = BENCHMARK_ROOT/"clustering"/options["name"]/suite/f"seed_{seed}"/dataset
    base.mkdir(parents=True,exist_ok=True)
    rows = pd.DataFrame({"image_index":outer_view["indices"],"role":outer_images.role,"known":outer_images.known,
                         "identity":outer_images.identity,**predictions})
    rows.to_csv(base/"outer_queries_and_gallery.csv",index=False)
    cal = BENCHMARK_ROOT/"calibration"/options["name"]/suite/f"seed_{seed}"/dataset
    cal.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(trial_records).to_csv(cal/"threshold_trials.csv.gz",index=False)
    pd.DataFrame({"a":outer.a,"b":outer.b,"same_id":outer.same_id,"pair_sample":outer.pair_sample,
                  **outer_probabilities}).to_csv(cal/"outer_pair_probabilities.csv.gz",index=False)
    store_json(cal/"model_comparisons.json",cache_calibrations)
    record={
        "species":dataset,"seed":seed,"suite":suite,"selected_by_threshold_validation":best_name,
        "runs":selected_results,"unavailable":unavailable,"runtime_seconds":perf_counter()-started,
        "pair_sampling":"reported pair metrics are for the labeled positive/hard/random sample",
    }
    store_json(base/"metrics.json",record)
    print(dataset,seed,suite,"DINOv2",dino_metrics["mixed_query"]["ari"],"selected",best_name,
          selected_results[best_name]["scores"]["mixed_query"]["ari"],flush=True)
    return record


def texas_report(options, frame, unit, variants=("raw","lizard_ventral")):
    dataset = "TexasHornedLizards"
    images = frame[frame.dataset.eq(dataset)]
    indices = images.image_index.to_numpy()
    n = len(indices)
    lookup = pd.Series(np.arange(n),index=indices)
    cosine = np.clip(unit[indices] @ unit[indices].T,-1,1)
    np.fill_diagonal(cosine,1)
    dino_cluster = {
        method:len(set(cluster_predictions((cosine+1)/2,method,.85))) for method in STRATEGIES
    }
    output = {"images":n,"labeled_images":0,"expected_pairs":n*(n-1)//2,
              "ari":None,"ami":None,"known_unknown_ari":None,"reason":"Official Texas images have no public identity labels",
              "dino_threshold_0_85_rescaled_cluster_counts":dino_cluster,"local":{}}
    for variant in variants:
        table=stats_table(options,dataset,variant,"aliked")
        if table is None:
            continue
        cases={}
        for cap,stats in table.groupby("cap"):
            by_geo={}
            complete=len(stats)==n*(n-1)//2
            for geo in GEOMETRIES:
                score = (stats.median_confidence * np.clip(stats.matches/24,0,1)
                         if geo=="none" else stats.median_confidence * np.clip(stats[f"{geo}_inliers"]/24,0,1))
                matrix = np.eye(n)
                a=stats.a.map(lookup).to_numpy()
                b=stats.b.map(lookup).to_numpy()
                matrix[a,b]=matrix[b,a]=score
                counts={
                    method:{str(cut):len(set(cluster_predictions(matrix,method,cut))) for cut in (.35,.55,.75)}
                    for method in STRATEGIES
                } if complete else None
                by_geo[geo]={"cluster_count_sensitivity":counts,"positive_score_pairs":int((score>0).sum()),
                             "median_score":float(score.median()),"score_rule":"median confidence * min(positive_count/24,1)"}
            cases[str(cap)]={"pairs":len(stats),"all_pairs_complete":complete,
                             "average_matches":float(stats.matches.mean()),"geometry":by_geo}
        output["local"][variant]=cases
    target=BENCHMARK_ROOT/"clustering"/options["name"]/"TexasHornedLizards_unlabeled.json"
    store_json(target,output)
    return output


def full_known_rerank(options, stage):
    seed = options["local_evaluation_seeds"][-1]
    output = BENCHMARK_ROOT/"pair_benchmark"/options["name"]/"full_known_rerank"
    output.mkdir(parents=True,exist_ok=True)
    for dataset in ("LynxID2025","SeaTurtleID2022"):
        roles = split_frames(options,seed,dataset)
        images, _, ranking = roles["holdout"]
        ranking = ranking[ranking["query"].isin(images.loc[images.known,"image_index"])].copy()
        ranking["locally_sampled"] = True
        ranking["a"] = ranking[["query","gallery"]].min(axis=1)
        ranking["b"] = ranking[["query","gallery"]].max(axis=1)
        target = ranking[["a","b"]].drop_duplicates().sort_values(["a","b"])
        directory = BENCHMARK_ROOT/"clustering"/options["name"]
        suite = "raw" if dataset == "LynxID2025" else "full"
        path = directory/suite/f"seed_{seed}"/dataset/"metrics.json"
        if not path.is_file():
            path = directory/"raw"/f"seed_{seed}"/dataset/"metrics.json"
        selected = load_json(path)["runs"]
        result = {"seed":seed,"cosine_only":retrieval(images,ranking),"matchers":{}}
        for method in ("aliked","disk"):
            chosen = selected[method]
            cap, geo, mode = chosen["keypoint_cap"],chosen["geometry"],chosen["calibrator"]
            raw = stats_table(options,dataset,"raw",method)
            raw=raw[raw.cap.eq(cap)]
            scope=output/dataset
            scope.mkdir(parents=True,exist_ok=True)
            if stage == "plan":
                remaining = target.merge(raw[["a","b"]],on=["a","b"],how="left",indicator=True)
                remaining.loc[remaining._merge.eq("left_only"),["a","b"]].to_csv(scope/f"{method}.csv",index=False)
                store_json(scope/f"{method}.json",{"cap":cap,"geometry":geo,"calibrator":mode})
                print(dataset,method,cap,int(remaining._merge.eq("left_only").sum()),flush=True)
                continue

            plan = load_json(scope/f"{method}.json")
            if plan != {"cap":cap,"geometry":geo,"calibrator":mode}:
                raise ValueError(f"Rerank plan does not correspond to the selected validation model: {dataset} {method}")
            more = stats_table(options,dataset,"rerank",method)
            table = pd.concat([raw,more],ignore_index=True) if more is not None else raw
            candidates = attach_statistics(target,table[table.cap.eq(cap)])
            if candidates is None:
                raise ValueError(f"Incomplete full reranking table: {dataset}/{method}")
            training = attach_statistics(roles["fit"][1],raw)
            predictor,_ = fit_calibration(training,geo,mode)
            probability=predictor(candidates)
            candidates["local_probability"]=probability
            scores={(a,b):p for a,b,p in zip(candidates.a,candidates.b,probability)}
            result["matchers"][method]={
                **plan,"retrieval":retrieval(images,ranking,scores),"scored_pairs":len(candidates),
                "score":"0.5 rescaled cosine + 0.5 calibrated local score",
            }
            ranked=ranking.merge(candidates[["a","b","local_probability"]],on=["a","b"],how="left")
            ranked["rerank_score"]=(ranked.cosine+1)*.25+ranked.local_probability*.5
            ranked.sort_values(["query","rerank_score","rank"],ascending=[True,False,True],inplace=True)
            ranked["rerank_rank"]=ranked.groupby("query").cumcount()+1
            ranked.to_csv(scope/f"{method}_ranking.csv.gz",index=False)
        if stage == "score":
            store_json(directory/"full_known_rerank"/f"{dataset}.json",result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=DEFAULT_CONFIG)
    parser.add_argument("--seed",type=int)
    parser.add_argument("--dataset")
    parser.add_argument("--variants",nargs="+",default=["raw"])
    parser.add_argument("--dino-only",action="store_true")
    parser.add_argument("--full-known-rerank",choices=["plan","score"])
    args=parser.parse_args()
    options=config(args.config)
    if args.full_known_rerank:
        full_known_rerank(options,args.full_known_rerank)
        return
    unit=np.load(BENCHMARK_ROOT/"dinov2"/options["name"]/"embeddings_l2.npy",mmap_mode="r")
    frame=read_dataset(options)
    if args.dataset=="TexasHornedLizards":
        texas_report(options,frame,unit)
        return
    datasets=[args.dataset] if args.dataset else sorted(frame.loc[frame.identity.ne(""),"dataset"].unique())
    seeds=[args.seed] if args.seed else options["seeds"]
    for seed in seeds:
        for dataset in datasets:
            evaluate_species(options,dataset,seed,unit,tuple(args.variants),args.dino_only)


if __name__=="__main__":
    main()
