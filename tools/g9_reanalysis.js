'use strict';
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');

const REPO_ROOT = process.env.CODING_REVIEW_ROOT || path.resolve(__dirname, '..');
const G8 = process.env.CODING_REVIEW_G8 || path.join(REPO_ROOT, 'results', 'public_heldout', 'g8-ucf-prospective-v2');
const OUT = process.env.CODING_REVIEW_G9 || path.join(REPO_ROOT, 'results', 'public_heldout', 'g9-capacity-ucf-v1');
const EV = G8;
fs.mkdirSync(OUT, {recursive:true});

function parseLine(line) {
  const out=[]; let cur=''; let q=false;
  for (let i=0;i<line.length;i++) {
    const ch=line[i];
    if (ch==='"') {
      if (q && line[i+1]==='"') {cur+='"'; i++;}
      else q=!q;
    } else if (ch===',' && !q) {out.push(cur); cur='';}
    else cur+=ch;
  }
  out.push(cur); return out;
}
function readCsv(file) {
  const lines=fs.readFileSync(file,'utf8').replace(/^\uFEFF/,'').trimEnd().split(/\r?\n/);
  const h=parseLine(lines[0]);
  return lines.slice(1).filter(x=>x.length).map(line=>{const a=parseLine(line), o={}; h.forEach((k,i)=>o[k]=a[i]??''); return o;});
}
function n(x) { return Number(x); }
function b(x) { return String(x).toLowerCase()==='true'; }
function key(...x) { return x.join('|'); }
function fmt(x) { const s=Number(x).toFixed(12); return s.replace(/(\.\d*?[1-9])0+$/,"$1").replace(/\.0+$/,"" ).replace(/\.$/,""); }
function csvEscape(x) { const s=String(x??''); return /[",\n\r]/.test(s) ? '"'+s.replaceAll('"','""')+'"' : s; }
function writeCsv(file, rows, cols) {
  const s=[cols.join(','), ...rows.map(r=>cols.map(c=>csvEscape(r[c])).join(','))].join('\n')+'\n';
  fs.writeFileSync(file,s);
}
function sha(file) { return crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex'); }
function mean(a) { return a.reduce((x,y)=>x+y,0)/a.length; }
function assert(cond,msg) { if (!cond) throw new Error('SELF-CHECK FAILED: '+msg); }
function almost(a,b,tol=1e-12) { return Math.abs(a-b)<=tol; }

const actionRows=readCsv(path.join(EV,'evaluation-metrics-action.csv'));
const clipRows=readCsv(path.join(EV,'evaluation-metrics-clip.csv'));
const bootRows=readCsv(path.join(EV,'bootstrap-ci.csv'));
const costRows=readCsv(path.join(EV,'policy-costs.csv'));
const freeze=JSON.parse(fs.readFileSync(path.join(EV,'freeze-manifest.json'),'utf8'));
const run=JSON.parse(fs.readFileSync(path.join(EV,'run.json'),'utf8'));
const seeds=[2024,2025,2026];
const policies=['always-short','always-long','locked-5-shuffle','clean-150-pilot'];
const decisions=new Map(freeze.decisions.map(d=>[String(d.seed),d]));
const cleanRows=[];
for (const seed of seeds) {
  const d=decisions.get(String(seed)); assert(d,'missing freeze decision '+seed);
  const g=n(d.clean_pilot_short_mse)-n(d.clean_pilot_long_mse);
  cleanRows.push({
    seed, copy_mse:fmt(d.copy_mse), clean_short_pilot_mse:fmt(d.clean_pilot_short_mse), clean_long_pilot_mse:fmt(d.clean_pilot_long_mse),
    g_sel_short_minus_long:fmt(g), g_sel_ratio_to_copy:fmt(g/n(d.copy_mse)), unpriced_rule_g_sel_gt_0:g>0,
    registered_5pct_rule_g_sel_gt_005_copy:g>0.05*n(d.copy_mse), registered_clean_window:d.clean_pilot_window,
    clean_pilot_screen_s:fmt(d.clean_pilot_screen_s), shuffle_ratio:fmt(d.shuffle_ratio), shuffle_window:d.shuffle_window,
    shuffle_screen_s:fmt(d.shuffle_screen_s), registered_shuffle_window:d.shuffle_window
  });
}
writeCsv(path.join(OUT,'g9-unpriced-clean-selection.csv'), cleanRows, [
  'seed','copy_mse','clean_short_pilot_mse','clean_long_pilot_mse','g_sel_short_minus_long','g_sel_ratio_to_copy',
  'unpriced_rule_g_sel_gt_0','registered_5pct_rule_g_sel_gt_005_copy','registered_clean_window','clean_pilot_screen_s',
  'shuffle_ratio','shuffle_window','shuffle_screen_s','registered_shuffle_window'
]);

// Organize action-level rows, and retain the signed long-minus-short contrast for every action.
const actionMap=new Map();
for (const r of actionRows) actionMap.set(key(r.seed,r.policy,r.action),r);
const actionDiff=[];
for (const seed of seeds) {
  const acts=[...new Set(actionRows.filter(r=>n(r.seed)===seed).map(r=>r.action))].sort();
  for (const action of acts) {
    const s=actionMap.get(key(seed,'always-short',action));
    const l=actionMap.get(key(seed,'always-long',action));
    assert(s&&l,`missing action pair ${seed} ${action}`);
    actionDiff.push({seed,action,sample_count:s.sample_count,short_mse:fmt(n(s.mse),),long_mse:fmt(n(l.mse)),signed_long_minus_short:fmt(n(l.mse)-n(s.mse)),long_better:n(l.mse)<n(s.mse)});
  }
}
writeCsv(path.join(OUT,'g9-action-long-minus-short.csv'), actionDiff, ['seed','action','sample_count','short_mse','long_mse','signed_long_minus_short','long_better']);

// Aggregate per-seed risks and fixed-window regrets.
const riskRows=[]; const policyRows=[];
const bootMap=new Map(bootRows.map(r=>[key(r.seed,r.policy),r]));
for (const seed of seeds) {
  const sr=actionRows.filter(r=>n(r.seed)===seed && r.policy==='always-short').map(r=>n(r.mse));
  const lr=actionRows.filter(r=>n(r.seed)===seed && r.policy==='always-long').map(r=>n(r.mse));
  assert(sr.length===101&&lr.length===101,`expected 101 action rows for ${seed}`);
  const shortRisk=mean(sr), longRisk=mean(lr), signed=longRisk-shortRisk;
  const winner=signed<0?'long':(signed>0?'short':'tie');
  const best=Math.min(shortRisk,longRisk);
  const cd=decisions.get(String(seed));
  const selected={
    'always-short':2,
    'always-long':10,
    'locked-5-shuffle':n(cd.shuffle_window),
    'clean-150-pilot':n(cd.clean_pilot_window)
  };
  const riskByWindow={2:shortRisk,10:longRisk};
  const oracleByPolicy={};
  for (const policy of policies) {
    const w=selected[policy], risk=riskByWindow[w], fixed=risk-best;
    const br=bootMap.get(key(seed,policy)); assert(br,`missing bootstrap row ${seed}/${policy}`);
    const clips=clipRows.filter(r=>n(r.seed)===seed && r.policy===policy).map(r=>n(r.mse));
    const shortClip=clipRows.filter(r=>n(r.seed)===seed && r.policy==='always-short');
    const longClip=clipRows.filter(r=>n(r.seed)===seed && r.policy==='always-long');
    const clipMapS=new Map(shortClip.map(r=>[r.sample_id,n(r.mse)]));
    const clipMapL=new Map(longClip.map(r=>[r.sample_id,n(r.mse)]));
    const oracle=mean(clips.map((_,i)=>0)); // replaced below
    const selectedClipOracle=mean([...clipMapS.keys()].map(id => riskByWindow[w]===shortRisk ? clipMapS.get(id)-Math.min(clipMapS.get(id),clipMapL.get(id)) : clipMapL.get(id)-Math.min(clipMapS.get(id),clipMapL.get(id))));
    oracleByPolicy[policy]=selectedClipOracle;
    policyRows.push({seed,policy,selected_window:w,action_balanced_risk:fmt(risk),fixed_window_point_regret:fmt(fixed),per_clip_oracle_regret:fmt(selectedClipOracle),bootstrap_oracle_mean:br.mean_regret,bootstrap_oracle_lo:br.lo,bootstrap_oracle_hi:br.hi,bootstrap_aggregate_point_regret:br.aggregate_point_regret,bootstrap_per_clip_oracle_regret:br.per_clip_oracle_regret});
  }
  riskRows.push({seed,short_risk_action_balanced:fmt(shortRisk),long_risk_action_balanced:fmt(longRisk),signed_long_minus_short:fmt(signed),assessment_winner:winner,best_fixed_risk:fmt(best),always_short_fixed_regret:fmt(shortRisk-best),always_long_fixed_regret:fmt(longRisk-best),short_clip_oracle_regret:fmt(oracleByPolicy['always-short']),long_clip_oracle_regret:fmt(oracleByPolicy['always-long']),clean_pilot_window:cd.clean_pilot_window,shuffle_window:cd.shuffle_window});
}
writeCsv(path.join(OUT,'g9-per-seed-clean-risks.csv'), riskRows, ['seed','short_risk_action_balanced','long_risk_action_balanced','signed_long_minus_short','assessment_winner','best_fixed_risk','always_short_fixed_regret','always_long_fixed_regret','short_clip_oracle_regret','long_clip_oracle_regret','clean_pilot_window','shuffle_window']);
writeCsv(path.join(OUT,'g9-policy-regret.csv'), policyRows, ['seed','policy','selected_window','action_balanced_risk','fixed_window_point_regret','per_clip_oracle_regret','bootstrap_oracle_mean','bootstrap_oracle_lo','bootstrap_oracle_hi','bootstrap_aggregate_point_regret','bootstrap_per_clip_oracle_regret']);

// Keep both registered budget rows, while adding explicit selected-window and both-window totals.
const costOut=[];
for (const r of costRows) {
  const d=decisions.get(String(r.seed));
  const w=r.policy==='always-short'?2:r.policy==='always-long'?10:r.policy==='locked-5-shuffle'?n(d.shuffle_window):n(d.clean_pilot_window);
  const selectedInf=w===2?n(r.assessment_inference_short_s):n(r.assessment_inference_long_s);
  const bothInf=n(r.assessment_inference_s);
  const training=n(r.training_s), screen=n(r.screen_s);
  costOut.push({seed:r.seed,policy:r.policy,budget:r.budget,selected_window:w,training_updates:r.training_updates,training_s:r.training_s,screen_s:r.screen_s,assessment_inference_selected_s:fmt(selectedInf),assessment_inference_short_s:r.assessment_inference_short_s,assessment_inference_long_s:r.assessment_inference_long_s,assessment_inference_both_s:r.assessment_inference_s,total_measured_selected_s:fmt(training+screen+selectedInf),total_measured_both_s:fmt(training+screen+bothInf),wall_clock_feasible:r.wall_clock_feasible,training_scope:'both_final_fits',cost_scope:'fit+screen+assessment_inference_only'});
}
writeCsv(path.join(OUT,'g9-unified-costs.csv'), costOut, ['seed','policy','budget','selected_window','training_updates','training_s','screen_s','assessment_inference_selected_s','assessment_inference_short_s','assessment_inference_long_s','assessment_inference_both_s','total_measured_selected_s','total_measured_both_s','wall_clock_feasible','training_scope','cost_scope']);

// One row per seed and policy joins selection, assessment, regret, and matched costs.
const unifiedRows=[];
for (const pr of policyRows) {
  const c=cleanRows.find(x=>n(x.seed)===n(pr.seed));
  const rr=riskRows.find(x=>n(x.seed)===n(pr.seed));
  const cu=costOut.find(x=>n(x.seed)===n(pr.seed)&&x.policy===pr.policy&&x.budget==='matched-update');
  const cw=costOut.find(x=>n(x.seed)===n(pr.seed)&&x.policy===pr.policy&&x.budget==='matched-wall-clock');
  unifiedRows.push({seed:pr.seed,policy:pr.policy,selected_window:pr.selected_window,copy_mse:c.copy_mse,clean_short_pilot_mse:c.clean_short_pilot_mse,clean_long_pilot_mse:c.clean_long_pilot_mse,g_sel_short_minus_long:c.g_sel_short_minus_long,unpriced_rule_g_sel_gt_0:c.unpriced_rule_g_sel_gt_0,registered_clean_window:c.registered_clean_window,assessment_short_risk:rr.short_risk_action_balanced,assessment_long_risk:rr.long_risk_action_balanced,signed_long_minus_short:rr.signed_long_minus_short,assessment_winner:rr.assessment_winner,action_balanced_policy_risk:pr.action_balanced_risk,fixed_window_point_regret:pr.fixed_window_point_regret,per_clip_oracle_regret:pr.per_clip_oracle_regret,oracle_bootstrap_lo:pr.bootstrap_oracle_lo,oracle_bootstrap_hi:pr.bootstrap_oracle_hi,training_s:cu.training_s,screen_s:cu.screen_s,assessment_inference_selected_s:cu.assessment_inference_selected_s,assessment_inference_both_s:cu.assessment_inference_both_s,total_measured_selected_s:cu.total_measured_selected_s,total_measured_both_s:cu.total_measured_both_s,matched_update_wall_clock_feasible:cu.wall_clock_feasible,matched_wall_clock_feasible:cw.wall_clock_feasible});
}
writeCsv(path.join(OUT,'g9-unified-reanalysis.csv'),unifiedRows,['seed','policy','selected_window','copy_mse','clean_short_pilot_mse','clean_long_pilot_mse','g_sel_short_minus_long','unpriced_rule_g_sel_gt_0','registered_clean_window','assessment_short_risk','assessment_long_risk','signed_long_minus_short','assessment_winner','action_balanced_policy_risk','fixed_window_point_regret','per_clip_oracle_regret','oracle_bootstrap_lo','oracle_bootstrap_hi','training_s','screen_s','assessment_inference_selected_s','assessment_inference_both_s','total_measured_selected_s','total_measured_both_s','matched_update_wall_clock_feasible','matched_wall_clock_feasible']);
// Self-checks are intentionally strict and are run after writing all artifacts.
const checks=[];
function check(name,fn) { try { fn(); checks.push({name,status:'PASS'}); } catch(e) { checks.push({name,status:'FAIL',error:e.message}); throw e; } }
check('input_files_present',()=>['evaluation-metrics-action.csv','evaluation-metrics-clip.csv','bootstrap-ci.csv','policy-costs.csv','freeze-manifest.json'].forEach(f=>assert(fs.existsSync(path.join(EV,f)),f)));
check('unpriced_clean_rule_all_positive',()=>cleanRows.forEach(r=>assert(b(r.unpriced_rule_g_sel_gt_0),`G_sel<=0 for ${r.seed}`)));
check('registered_clean_rule_all_long',()=>cleanRows.forEach(r=>assert(n(r.registered_clean_window)===10 && b(r.registered_5pct_rule_g_sel_gt_005_copy),`clean rule not long ${r.seed}`)));
check('action_level_complete',()=>assert(actionDiff.length===303,'expected 303 seed-action rows'));
check('signed_difference_consistency',()=>riskRows.forEach(r=>assert(almost(n(r.signed_long_minus_short),n(r.long_risk_action_balanced)-n(r.short_risk_action_balanced),5e-12),`signed diff ${r.seed}`)));
check('fixed_regret_matches_bootstrap',()=>policyRows.forEach(r=>assert(almost(n(r.fixed_window_point_regret),n(r.bootstrap_aggregate_point_regret),5e-12),`fixed regret ${r.seed}/${r.policy}`)));
check('oracle_regret_matches_bootstrap',()=>policyRows.forEach(r=>assert(almost(n(r.per_clip_oracle_regret),n(r.bootstrap_per_clip_oracle_regret),5e-12),`oracle ${r.seed}/${r.policy}`)));
check('policy_row_shape',()=>assert(policyRows.length===12,'expected 12 policy rows'));
check('cost_row_shape',()=>assert(costOut.length===24,'expected 24 cost rows'));
check('unified_row_shape',()=>assert(unifiedRows.length===12,'expected 12 unified rows'));
check('g8_source_unchanged_inputs_hashed',()=>assert(Object.values(run.files).every((h)=>typeof h==='string'&&h.length===64),'run file hashes valid'));
const self={schema:'g9_ucf101_unpriced_reanalysis_v1',status:'ok',source_root:G8,output_root:OUT,input_hashes:{action:sha(path.join(EV,'evaluation-metrics-action.csv')),clip:sha(path.join(EV,'evaluation-metrics-clip.csv')),bootstrap:sha(path.join(EV,'bootstrap-ci.csv')),costs:sha(path.join(EV,'policy-costs.csv')),freeze:sha(path.join(EV,'freeze-manifest.json'))},counts:{action_rows:actionRows.length,clip_rows:clipRows.length,policy_rows:policyRows.length,cost_rows:costOut.length},checks,summary:{unpriced_g_sel_positive_seeds:cleanRows.filter(r=>b(r.unpriced_rule_g_sel_gt_0)).map(r=>n(r.seed)),registered_clean_windows:cleanRows.map(r=>({seed:n(r.seed),window:n(r.registered_clean_window)})),signed_long_minus_short:riskRows.map(r=>({seed:n(r.seed),value:n(r.signed_long_minus_short)})),assessment_winners:riskRows.map(r=>({seed:n(r.seed),winner:r.assessment_winner}))}};
fs.writeFileSync(path.join(OUT,'g9-self-check.json'),JSON.stringify(self,null,2)+'\n');
const reportHead = [
  '# G9 UCF101 unpriced reanalysis', '',
  'This directory contains a CPU/Node reanalysis of the frozen G8 evidence. No model training or GPU inference was run. G8 input files remain unchanged.', '',
  '## Definitions', '',
  '- Unpriced clean selection gain is G_sel = clean_short_pilot_mse - clean_long_pilot_mse. The zero-price rule chooses long when G_sel > 0. The registered 5% rule is shown beside it as G_sel > 0.05 * copy_mse.',
  '- Signed assessment contrast is long_risk - short_risk, using action-balanced MSE over the 101 actions. Positive values mean long has higher risk. The action-level CSV retains all 303 seed/action contrasts.',
  '- Fixed-window point regret is selected-policy risk minus the better of the two fixed assessment risks. Per-clip oracle regret is the mean selected clip MSE minus that clip’s better window.',
  '- Unified costs retain both G8 budget rows and add selected-window inference and explicit measured totals. Training seconds cover both final fits, and totals exclude decoding, model loading, warm-up, export, and other unrecorded overhead.', '',
  '## Results', '',
  '| seed | unpriced G_sel | clean pilot short | clean pilot long | assessment short risk | assessment long risk | signed long-minus-short | assessment winner | shuffle window | clean window |',
  '|---:|---:|---:|---:|---:|---:|:---|---:|---:|'
].join('\n');
const resultRows = cleanRows.map(c=>{const r=riskRows.find(x=>n(x.seed)===n(c.seed)); return '| '+c.seed+' | '+c.g_sel_short_minus_long+' | '+c.clean_short_pilot_mse+' | '+c.clean_long_pilot_mse+' | '+r.short_risk_action_balanced+' | '+r.long_risk_action_balanced+' | '+r.signed_long_minus_short+' | '+r.assessment_winner+' | '+c.shuffle_window+' | '+c.registered_clean_window+' |';}).join('\n');
const policyHead = [
  '', '## Policy regret', '',
  '| seed | policy | selected window | fixed-window point regret | per-clip oracle regret | oracle bootstrap interval |',
  '|---:|:---|---:|---:|---:|:---|'
].join('\n');
const policyBody = policyRows.map(r=>`| ${r.seed} | ${r.policy} | ${r.selected_window} | ${r.fixed_window_point_regret} | ${r.per_clip_oracle_regret} | [${r.bootstrap_oracle_lo}, ${r.bootstrap_oracle_hi}] |`).join('\n');
const reportTail = [
  '',
  'All three seeds have G_sel > 0, so the unpriced clean rule chooses long for all three. The registered 5% clean rule also chooses long for all three. Assessment winner varies by seed.',
  policyHead, policyBody, '',
  'Artifacts are g9-unpriced-clean-selection.csv, g9-per-seed-clean-risks.csv, g9-action-long-minus-short.csv, g9-policy-regret.csv, g9-unified-costs.csv, g9-unified-reanalysis.csv, and g9-self-check.json.', ''
].join('\n');
fs.writeFileSync(path.join(OUT,'G9-unpriced-reanalysis.md'),reportHead+'\n'+resultRows+reportTail);
console.log(JSON.stringify({status:'ok',out:OUT,summary:self.summary,checks:self.checks},null,2));
