'use strict';
const $ = (selector) => document.querySelector(selector);
const states = {'not-applicable':'다른 과목 · 적용 안 함','review-correct':'정답 · 심리 추론 검토 필요','review-wrong':'오답 · 심리 추론 검토 필요','quality-rejected':'클리셰 추론으로 오답 처리','recovered-correct':'추론에서 복구한 정답','recovered-wrong':'추론에서 복구한 오답',empty:'미측정',correct:'정답',wrong:'오답',context:'컨텍스트 초과',limit:'생성 토큰 한도',parse:'답안 해석 실패',error:'실행 오류'};
const phases = {running:'진행 중',complete:'완료',queued:'대기',partial:'일부 측정'};
const taskNames = {murder_mysteries:'살인 추론',object_placements:'물체 위치',team_allocation:'팀 배정'};
const nf = new Intl.NumberFormat('ko-KR');
let run = new URLSearchParams(location.search).get('run') || '';
let snapshot = null;
let busy = false;
let gridData = null;
let cells = new Map();
let cardNodes = new Map();
function el(tag, className, content) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (content !== undefined) node.textContent = content;
  return node;
}
function fmt(n) { return nf.format(n || 0); }
function vectorName(number, modeProbe) {
  if (run === 'wspo-loop-fresh-20261205' && number === 0) return '새 롤아웃 / 벡터 미적용';
  if (run === 'musr-qlora-fresh-loop400-rebuilt88-full150' && number === 588) return 'Gemma 4 QLoRA + fresh Loop 400 / recovered WSPO 88';
  if (run === 'musr-qlora-fresh-loop400-unsteered-full150' && number === 400) return 'Gemma 4 QLoRA + fresh Loop 400 / no WSPO';
  if (run === 'musr-qlora-fresh-loop400-vector88-full150' && number === 488) return 'Gemma 4 QLoRA + fresh Loop 400 / WSPO 88';
  if (run === 'musr-lumen4moe-8k400-vector88-full150' && number === 488) return 'Lumen 400step + WSPO 88 / Loop 3';
  if (run === 'musr-loop-adapter-3420-val103') {
    return {1:'원본 T=1', 3:'공개 Loop T=3', 3420:'내부 SFT 3420 · T=3'}[number];
  }
  return modeProbe && number === 0 ? '벡터 미적용' : `Vector ${String(number).padStart(2,'0')}`;
}
function duration(seconds) {
  if (seconds == null || !Number.isFinite(seconds)) return '계산 중';
  if (seconds <= 0) return '완료';
  const minutes = Math.ceil(seconds / 60);
  if (minutes < 60) return `약 ${minutes}분`;
  return `약 ${Math.floor(minutes / 60)}시간 ${minutes % 60}분`;
}
async function api(path, params={}) {
  const query = new URLSearchParams({run,...params});
  const response = await fetch(`/api/${path}?${query}`, {cache:'no-store'});
  if (!response.ok) {
    const error = new Error(`데이터를 불러오지 못했습니다 (${response.status})`);
    error.status = response.status;
    throw error;
  }
  return response.json();
}
function createCards(grid, data) {
  $('#cards').replaceChildren();
  cells = new Map();
  cardNodes = new Map();
  for (const card of grid.cards) {
    const article = el('article','vector-card');
    article.dataset.vector = card.number;
    const head = el('div','vector-head');
    const title = el('div','vector-title');
    const name = vectorName(card.number, data.mode_probe);
    title.append(el('span','vector-symbol','◇'),el('span','',`${name}${card.task?` · ${taskNames[card.task]}`:''}`));
    const badge = el('span','state','대기');
    head.append(title,badge);
    const metrics = el('div','vector-metrics');
    const score = el('div','vector-score');
    const correct = el('span','','—');
    const denominator=el('small','',` / ${card.cells.length}`);
    score.append(correct,denominator);
    const accuracy = el('div','vector-accuracy');
    const percentage = el('b','','—');
    const scoreLabel=el('span','',' 필터 적용');
    accuracy.append(percentage,scoreLabel);
    const comparison=el('div','score-comparison');
    const unfiltered=el('div');
    const rejected=el('div');
    comparison.append(unfiltered,rejected);
    metrics.append(score,accuracy);
    const questionGrid = el('div',card.cells.length > 500 ? 'question-grid question-grid-wide' : 'question-grid');
    questionGrid.setAttribute('aria-label',`${name} 문항 결과`);
    const buttons = [];
    card.cells.forEach((cell,index) => {
      const button = el('button','question-cell cell-empty');
      button.type = 'button';
      button.dataset.vector = card.number;
      button.dataset.key = cell.key;
      button.dataset.id = cell.id;
      button.dataset.index = index;
      questionGrid.append(button);
      buttons.push(button);
    });
    cells.set(card.number,buttons);
    const footer = el('div','vector-footer');
    const completion = el('span','','0개 측정');
    const token = el('span','','— tokens');
    footer.append(completion,token);
    const track = el('div','vector-track');
    const fill = el('div');
    track.append(fill);
    article.append(head,metrics,comparison,questionGrid,footer,track);
    $('#cards').append(article);
    cardNodes.set(card.number,{article,badge,correct,denominator,percentage,scoreLabel,unfiltered,rejected,completion,token,fill});
  }
}
function updateCards(grid, data) {
  const metrics = new Map(data.vectors.map(v=>[v.number,v]));
  for (const card of grid.cards) {
    const nodes = cardNodes.get(card.number);
    const metric = metrics.get(card.number);
    if (!nodes || !metric) continue;
    nodes.article.className = `vector-card is-${metric.state}`;
    nodes.badge.textContent = metric.resuming ? '끊긴 응답 재개 중' : phases[metric.state] || metric.state;
    nodes.denominator.textContent=` / ${metric.total}`;
    nodes.correct.textContent = metric.completed ? fmt(metric.correct) : '—';
    nodes.percentage.textContent = metric.completed ? `${(metric.accuracy*100).toFixed(1)}%` : '—';
    const answerOnly=['answer_only','aeonthic_native'].includes(data.configuration.grading_mode);
    nodes.scoreLabel.textContent=answerOnly?' 정오 채점':' 필터 적용';
    nodes.unfiltered.hidden=answerOnly;
    nodes.unfiltered.textContent=metric.completed ? `필터 미적용 ${metric.unfiltered_correct} / ${metric.completed} · ${(metric.unfiltered_accuracy*100).toFixed(1)}%` : '필터 미적용 —';
    nodes.rejected.textContent=answerOnly?`채점 불가 ${metric.ungradable}건${data.mode_probe?'':' · 학습 데이터에서 제외'}`:`클리셰 제외 ${metric.quality_rejected}건 · 제외 전 정답 ${metric.quality_rejected_correct}건`;
    const taskComparison=data.configuration.routing && data.post_eval_job?.by_task?.[card.task];
    if(taskComparison){nodes.unfiltered.hidden=false;nodes.unfiltered.textContent=`65번 ${taskComparison.baseline_correct}/${taskComparison.total} · 기존 최고 ${taskComparison.champion_correct}/${taskComparison.total} · 변화 ${taskComparison.delta_correct>=0?'+':''}${taskComparison.delta_correct}`;}
    nodes.rejected.title=metric.quality_rejected_ids.length ? `문항: ${metric.quality_rejected_ids.join(', ')}` : '제외된 문항 없음';
    nodes.completion.textContent = `${fmt(metric.completed)} / ${fmt(metric.total)} 측정${metric.reasoning_recovered ? ` · 추론 복구 ${metric.reasoning_recovered_correct}정답/${metric.reasoning_recovered}건` : ''}`;
    nodes.token.textContent = `${fmt(metric.tokens)} tokens`;
    nodes.fill.style.width = `${metric.total ? 100*metric.completed/metric.total : 0}%`;
    const buttons = cells.get(card.number);
    card.cells.forEach((cell,index) => {
      const state = cell.state || 'empty';
      const button = buttons[index];
      button.className = `question-cell cell-${state}${cell.quality_rejection && cell.unfiltered_correct ? ' cell-quality-rejected-correct' : ''}`;
      button.disabled = state === 'empty' || state === 'not-applicable';
      const label = `${vectorName(card.number, data.mode_probe)} · 문항 ${cell.id} · ${states[state]}${cell.quality_rejection ? ` · 필터 미적용 ${cell.unfiltered_correct?'정답':'오답'}` : ''}`;
      button.setAttribute('aria-label',label);
      button.dataset.tooltip = `${label}\n${cell.license_name ? `${cell.license_name} · ` : ''}${taskNames[cell.task] || cell.task}${cell.tokens ? ` · ${fmt(cell.tokens)} tokens` : ''}`;
    });
  }
}
function updateModeProbe(probe) {
  const panel = $('#mode-probe');
  panel.hidden = !probe;
  if (!probe) return;
  const labels = {none:'GPU 2 단독',tensor:'TP',expert:'EP'};
  const attempts = probe.attempts.map(attempt => {
    const label = labels[attempt.mode] || attempt.mode;
    const settings = attempt.fallback ? ' (대체 설정)' : '';
    const rate = attempt.tokens_per_second;
    return rate == null
      ? `${label}${settings} 실패 (${attempt.error})`
      : `${label}${settings} ${rate.toFixed(2)} tok/s`;
  });
  panel.textContent = [`평가 모드 ${labels[probe.selected]} · GPU ${probe.gpu_indices.join('·')}`, ...attempts].join('  /  ');
}
function updateOverview(data) {
  snapshot = data;
  const select = $('#run-select');
  if (!select.options.length) {
    for (const item of data.runs) {
      const option = el('option','',item.label);
      option.value = item.id;
      select.append(option);
    }
  }
  select.value = run;
  $('#overall').textContent = `${fmt(data.completed)} / ${fmt(data.total_requests)}`;
  $('#overall-sub').textContent = `${data.completed_vectors} / ${data.vectors.length} 벡터 완료`;
  $('#overall-bar').style.width = `${data.total_requests ? data.completed/data.total_requests*100 : 0}%`;
  const current = data.current;
  const paused = data.status.status === 'paused';
  $('#active').textContent = current && current.state === 'running' ? vectorName(current.number, data.mode_probe) : data.status.status === 'complete' ? '평가 완료' : data.status.status === 'recovering' ? '자동 복구 중' : data.status.status === 'failed' ? '평가 오류' : paused ? '평가 중단' : '대기';
  $('#active-sub').textContent = current && current.state === 'running' ? current.resuming ? `끊긴 응답 재개 중 · 현재 미완료 ${current.limited}건 · 총 생성 한도 16384` : `${current.completed} / ${current.total} 측정 · 잔여 ${duration(data.current_eta_seconds)}` : data.status.status === 'recovering' ? `저장된 지점에서 재시작 예정 · 재시도 ${data.status.attempt}회` : paused ? '저장된 결과 표시 중' : '현재 실행 중인 벡터 없음';
  if (data.status.phase === 'fresh_rollouts') {
    $('#active').textContent = 'WSPO 새 롤아웃 수집';
    $('#active-sub').textContent = `${data.status.completed_rollouts} / ${data.status.total_rollouts} 완료 / 이후 과목별 2개씩 총 6개 벡터 생성`;
  }
  if (data.status.phase === 'vectors_complete') {
    $('#active').textContent = 'WSPO 벡터 6개 생성 완료';
    $('#active-sub').textContent = '3개 과목 / 생성 한도와 완료 오답 분리';
  }
  if (data.status.phase === 'generating_vectors') {
    $('#active').textContent = 'WSPO 벡터 재생성 중';
    $('#active-sub').textContent = `구성 벡터 ${data.status.component} 생성 중 / ${data.status.components_completed} / ${data.status.components_total} 완료`;
  }
  if (data.status.phase === 'missing_inputs') {
    $('#active').textContent = '원본 입력 데이터 대기';
    $('#active-sub').textContent = '벡터 66 / 67 / 68 입력 파일 확인 필요';
  }
  $('#best-label').textContent=data.routing_result?'과목별 합산 성적':data.configuration.grading_mode==='aeonthic_native'?'최종 점수 · Aeonthic 채점':data.configuration.grading_mode==='answer_only'?'완료된 최고 점수 · 정오 채점':'완료된 최고 점수 · 필터 적용';
  $('#best').textContent = data.routing_result?`${data.routing_result.correct} / ${data.routing_result.total}`:data.best ? `${data.best.correct} / ${data.best.total}` : '—';
  $('#best-sub').textContent = data.routing_result?`과목별 벡터 조합 · ${(data.routing_result.accuracy*100).toFixed(1)}%`:data.best ? `${vectorName(data.best.number, data.mode_probe)} · ${(data.best.accuracy*100).toFixed(1)}% · ${fmt(data.best.tokens)} tokens` : '완료된 벡터 기준';
  $('#eta').textContent = data.status.status === 'complete' ? '완료' : paused ? '—' : duration(data.eta_seconds);
  $('#eta-sub').textContent = paused ? '' : data.eta_seconds ? `${new Date((data.now+data.eta_seconds)*1000).toLocaleString('ko-KR')} 예상` : '새로 처리한 문항의 속도 기준';
  const job=data.post_eval_job;
  updateModeProbe(data.mode_probe);
  const jobBanner=$('#post-eval-job');
  jobBanner.hidden=!job || !(job.display_runs?.includes(run) || job.evaluation?.endsWith('/'+run));
  if(!jobBanner.hidden){
    const phases={waiting_for_vector65:'65번 완료 대기',selecting_subject_winners:'과목별 우승 선정 · 데이터 준비',generating_subject_vector:'과목별 실험 벡터 생성 중',evaluating_subject_vectors:'과목별 실험 평가 중',experiment_complete:'과목별 실험 비교 완료',policy_changed_retrying:'변경된 채점 기준으로 입력 재확정',evaluating_candidates:'후보 19·43 측정 중',assembling_completed_evaluations:'완료된 평가 결과 결합',evaluating_new_vector:'새 벡터 65 측정 중',waiting_for_current_vector:'현재 벡터 Val 완료 대기',pausing_at_boundary:'현재 벡터 완료 후 정지',evaluating_priority_vector:'새 벡터 우선 측정 중',priority_complete:'새 벡터 우선 측정 완료',scheduled:'예약됨',waiting_for_evaluation:'전체 Eval 완료 대기',waiting_for_score_watcher:'마지막 채점 작업 종료 대기',final_scoring:'최종 재채점',freezing_training_inputs:'벡터 입력 확정',waiting_for_gpu:'GPU 대기',generating_vector:'새 벡터 생성 중',complete:'새 벡터 생성 완료',failed:'후속 작업 실패'};
    jobBanner.textContent=`후속 작업 · ${phases[job.status] || job.status} · 최종 채점 후 누적 데이터와 완료된 Eval 결과로 새 벡터를 생성하고 우선 측정합니다.${job.status==='failed'?` ${job.error}`:job.status==='complete'?` ${job.vector}`:''}`;
    if(job.display_runs?.includes('musr-subject-routing-20261124'))jobBanner.textContent=`과목별 실험 · ${phases[job.status] || job.status}${job.task?` · ${taskNames[job.task]}`:''} · 정오 채점 · 채점 불가 학습 제외${job.status==='experiment_complete'?` · 65번 ${job.result.baseline_correct}/${job.result.total} → 실험 ${job.result.experimental_correct}/${job.result.total} (${job.result.delta_correct>=0?'+':''}${job.result.delta_correct}) · 기존 최고 조합 대비 ${job.result.delta_vs_champions>=0?'+':''}${job.result.delta_vs_champions}`:job.status==='failed'?` · ${job.error}`:''}`;
  }
  $('#grid-count').textContent = data.configuration.routing?`${data.vectors.length} 과목 벡터 · 총 ${data.total_requests} 적용 문항`:`${data.vectors.length} vectors × ${data.total_cases} questions`;
  $('#updated').textContent = `마지막 동기화 ${new Date().toLocaleTimeString('ko-KR')}`;
  const config = data.configuration;
  const parts = [['동시 요청',`${config.parallel || 12}개`],['Temperature',config.temperature ?? '—'],['Vector scale',config.scale ?? '—'],['생성 한도',fmt(config.max_tokens)],['샘플링 seed',config.sampling_seed ?? '—']];
  $('#config').replaceChildren(...parts.map(([key,value])=>{
    const span = el('span','',key);
    span.append(el('b','',String(value)));
    return span;
  }));
  const gpuText = data.gpu.map((g,index)=>`GPU ${index} ${g.utilization}%`).join(' · ');
  $('#gpu-brief').textContent = gpuText || 'GPU 정보 없음';
  $('#gpus').replaceChildren(...data.gpu.map((g,index)=>{
    const node = el('div','gpu');
    node.append(el('strong','',`GPU ${index} · ${g.name}`),el('p','',`사용률 ${g.utilization}% · ${fmt(g.memory_used)} / ${fmt(g.memory_total)} MiB · ${g.temperature}°C`));
    const track=el('div','gpu-track'),fill=el('i');
    fill.style.width=`${g.utilization}%`;
    track.append(fill);node.append(track);
    return node;
  }));
}
async function refresh() {
  if (busy) return;
  busy = true;
  const requestedRun = run;
  try {
    let data;
    try {
      data = await api('overview');
    } catch (error) {
      if (!requestedRun || requestedRun !== run || error.status !== 400) throw error;
      data = await api('overview', {run:''});
    }
    if (requestedRun !== run) return;
    const grid = await api('grid', {run:data.run});
    if (requestedRun !== run) return;
    if (run !== data.run) {
      run = data.run;
      const url = new URL(location);
      url.searchParams.set('run', run);
      history.replaceState(null, '', url);
    }
    const previousSignature = gridData && `${gridData.cards.map(c=>c.number)}:${gridData.columns.map(c=>c.key)}`;
    const signature = `${grid.cards.map(c=>c.number)}:${grid.columns.map(c=>c.key)}`;
    if (signature !== previousSignature) createCards(grid,data);
    gridData = grid;
    updateOverview(data);
    updateCards(grid,data);
    $('#error').hidden = true;
    $('#connection').className='live';
    $('#connection').textContent=data.status.status==='complete'?'평가 완료 · LIVE':'LIVE · 자동 갱신';
  } catch (error) {
    $('#error').hidden=false;
    $('#error').textContent=`${error.message}. 기존 결과를 유지하고 다음 갱신 때 다시 연결합니다.`;
    $('#connection').className='live offline';
    $('#connection').textContent='연결 대기';
  } finally { busy=false; }
}
async function openCase(button) {
  const dialog=$('#case-dialog');
  $('#detail-title').textContent=`문항 ${button.dataset.id}`;
  $('#detail-kicker').textContent=vectorName(Number(button.dataset.vector), snapshot?.mode_probe);
  $('#detail-body').replaceChildren(el('p','','결과를 불러오는 중입니다.'));
  dialog.showModal();
  try {
    const row=await api('case',{vector:button.dataset.vector,key:button.dataset.key});
    const meta=el('div','detail-meta');
    meta.append(el('span','',row.correct?'정답':'오답 또는 실패'),el('span','',`Seed ${row.seed ?? '—'}`),el('span','',`Temperature ${row.temperature ?? '—'}`));
    const body=$('#detail-body');body.replaceChildren(meta);
    const section=(title,text)=>{const node=el('section','detail-section');node.append(el('h3','',title),el('div','detail-text',text));return node;};
    body.append(section('문제',row.question));
    if(row.choices.length){const choices=el('ol','choices');row.choices.forEach(choice=>choices.append(el('li','',typeof choice==='string'?choice:JSON.stringify(choice))));body.append(choices);}
    const label=n=>Array.isArray(n)?n.map(i=>row.labels?.[i] ?? String(i+1)).join(', '):Number.isInteger(n)?row.labels?.[n] ?? String(n+1):n ?? '해석 실패';
    body.append(section('판정',`정답 ${label(row.answer)} · 모델 선택 ${label(row.prediction)}`));
    if(row.quality_review_needed?.length){body.append(section('심리 추론 검토 필요',`자동 클리셰 탈락 대신 원래 정오 판정을 유지합니다.\n\n${row.quality_review_needed.map(item=>item.match.trim()).join('\n\n')}`));}
    if(row.quality_exemptions?.length){body.append(section('논리추론 예외',row.quality_exemptions.map(item=>[item.match.trim(),...(item.supporting_evidence || []).map(evidence=>`${evidence.source==='context'?'원문 근거':'추론 근거'}: ${evidence.match.trim()}`)].join('\n')).join('\n\n')));}
    if(row.quality_rejection){body.append(section('클리셰 필터 제외',`필터 미적용: ${row.unfiltered_correct?'정답':'오답'} · 필터 적용: 오답\n\n${row.quality_rejection.match}`));}
    if(row.reasoning_answer_checks?.length){body.append(section('선택지 최종 검토 제목',row.reasoning_answer_checks.map(item=>`${item.match} · ${row.reasoning_fallback?.kind==='final_check_candidate'&&row.reasoning_fallback?.start===item.start?'마지막 검토 대상으로 채점':'뒤의 선언 또는 검토가 우선'}`).join('\n')));}
    if(row.reasoning_fallback){body.append(section('Reasoning에서 답안 복구',`${['last_review_candidate','final_check_candidate'].includes(row.reasoning_fallback.kind)?'마지막 재검토 대상(보조 판정)':'마지막 마침표 종료 답안'}: ${row.reasoning_fallback.match}\n기존 최종 답안 파싱 실패를 추론에서 복구했습니다. ${row.quality_rejection?'클리셰 추론으로 정답 인정에서 제외됐습니다.':row.correct?'정답률에 정답으로 포함합니다.':'복구된 답이 정답과 다릅니다.'}`));}
    body.append(section('모델 답변',row.content || '(생성된 답변 없음)'));
    const reasoning=el('details','detail-section');reasoning.append(el('summary','','추론 보기'),el('div','detail-text',row.reasoning || '(저장된 추론 없음)'));body.append(reasoning);
  } catch(error) { $('#detail-body').replaceChildren(el('p','',error.message)); }
}
$('#cards').addEventListener('click',event=>{const button=event.target.closest('.question-cell');if(button&&!button.disabled)openCase(button);});
$('#close-dialog').addEventListener('click',()=>$('#case-dialog').close());
$('#case-dialog').addEventListener('click',event=>{if(event.target===$('#case-dialog')){const r=event.target.getBoundingClientRect();if(event.clientX<r.left||event.clientX>r.right||event.clientY<r.top||event.clientY>r.bottom)event.target.close();}});
$('#run-select').addEventListener('change',event=>{run=event.target.value;gridData=null;const url=new URL(location);url.searchParams.set('run',run);history.replaceState(null,'',url);if(!busy)refresh();});
$('#refresh').addEventListener('click',refresh);
$('#load-logs').addEventListener('click',async()=>{try{const number=snapshot?.current?.number ?? snapshot?.vectors[0]?.number ?? 27;const lines=await api('logs',{vector:number});$('#log-label').textContent=`Vector ${number} · 최근 55줄`;$('#logs').textContent=lines.join('\n') || '아직 로그가 없습니다.';}catch(error){$('#logs').textContent=error.message;}});
function tooltip(button,x,y){const tip=$('#tooltip');tip.textContent=button.dataset.tooltip;tip.hidden=false;tip.style.left=`${Math.max(8,Math.min(x+14,innerWidth-tip.offsetWidth-10))}px`;tip.style.top=`${Math.max(8,Math.min(y+14,innerHeight-tip.offsetHeight-10))}px`;}
$('#cards').addEventListener('pointermove',event=>{const button=event.target.closest('.question-cell');if(button)tooltip(button,event.clientX,event.clientY);else $('#tooltip').hidden=true;});
$('#cards').addEventListener('pointerleave',()=>$('#tooltip').hidden=true);
$('#cards').addEventListener('focusin',event=>{if(event.target.matches('.question-cell')){const rect=event.target.getBoundingClientRect();tooltip(event.target,rect.left,rect.bottom);}});
$('#cards').addEventListener('focusout',()=>$('#tooltip').hidden=true);
window.addEventListener('scroll',()=>$('#tooltip').hidden=true,{passive:true});
refresh();
setInterval(()=>{if(!document.hidden)refresh();},5000);
document.addEventListener('visibilitychange',()=>{if(!document.hidden)refresh();});
