import pandas as pd, numpy as np, hashlib, json, argparse
ap=argparse.ArgumentParser(); ap.add_argument("--data",required=True); a=ap.parse_args()
d=pd.read_csv(a.data); o={}
o["sha256"]=hashlib.sha256(open(a.data,"rb").read()).hexdigest(); o["rows"],o["cols"]=d.shape; o["students"]=int(d.student_id.nunique())
m=d.groupby("student_id").filter(lambda g:len(g)>1); o["students_multirow"]=int(m.student_id.nunique())
rps=d.groupby("student_id").size(); o["rows_per_student_range"]=[int(rps.min()),int(rps.max())]
for c in ["enrollment_type","course_level","device_type","device_os_version"]: o[f"inconsistent_within_student_{c}"]=float((m.groupby("student_id")[c].nunique()>1).mean())
o["label_constant_within_multirow_students"]=float((m.groupby("student_id").violation.nunique()==1).mean())
o["late_flag_rows"]=int(d.late_submission.sum()); o["time_to_deadline_min"]=float(d.time_to_deadline_hours.min())
o["rows_late_flag_with_nonnegative_gap"]=int(((d.late_submission==1)&(d.time_to_deadline_hours>=0)).sum())
ct=pd.crosstab(d.device_type,d.device_os_version); o["mobile_windows"]=int(ct.loc["mobile","Windows"]); o["desktop_ios"]=int(ct.loc["desktop","iOS"])
num=d.select_dtypes("number").drop(columns=["student_id"]); c=num.corr().abs().values.copy(); np.fill_diagonal(c,0); o["max_abs_corr"]=float(c.max()); o["mean_abs_corr"]=float(c.sum()/(c.shape[0]*(c.shape[0]-1)))
o["corr_total_attempt_count_vs_rows_per_student"]=float(np.corrcoef(d.total_attempt_count,d.student_id.map(rps))[0,1])
o["negative_values"]={k:int((d[k]<0).sum()) for k in ["avg_time_per_question_sec","session_duration_min","keystroke_variability_index"]}; o["score_above_100"]=int((d.score_percent>100).sum())
neg=(d.avg_time_per_question_sec<0)|(d.session_duration_min<0)|(d.keystroke_variability_index<0)|(d.score_percent>100); o["rows_with_out_of_range"]=int(neg.sum()); o["share_out_of_range"]=float(neg.mean())
cols=[c for c in num.columns if set(num[c].unique())>{0,1} or not set(num[c].unique())<={0,1}]
nb=[c for c in num.columns if not set(num[c].unique())<={0,1}]; o["n_nonbinary_numeric"]=len(nb)
q1=num[nb].quantile(.25); q3=num[nb].quantile(.75); iqr=q3-q1; out=((num[nb]<q1-1.5*iqr)|(num[nb]>q3+1.5*iqr)).any(axis=1); o["rows_with_iqr_outlier"]=int(out.sum()); o["share_iqr_outlier"]=float(out.mean())
o["class_counts"]=[int((d.violation==1).sum()),int((d.violation==0).sum())]; o["missing_cells"]=int(d.isna().sum().sum()); o["duplicate_rows"]=int(d.duplicated().sum())
# is score_std_across_attempts constant within student?
o["score_std_constant_within_student_share"]=float((m.groupby("student_id").score_std_across_attempts.nunique()==1).mean())
print(json.dumps(o,indent=1)); json.dump(o,open("data_checks.json","w"),indent=1)
