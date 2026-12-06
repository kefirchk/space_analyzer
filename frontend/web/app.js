const API=(window.SPACE_ANALYZER_API||'http://127.0.0.1:8000').replace(/\/$/,'');
let materials=[];
let renderedMaterials=new Map();
let catalogPage=1;
let catalogTotal=0;
let catalogPageSize='48';
let catalogLoading=false;
const $=id=>document.getElementById(id);
async function get(path){const r=await fetch(API+path);if(!r.ok){let d={};try{d=await r.json()}catch{}throw new Error(d.detail||`HTTP ${r.status}`)}return r.json()}
function esc(v=''){return String(v).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function imageUrl(m){return `${API}/api/materials/${encodeURIComponent(m.sample_id)}/image`}
function card(m){const title=esc(m.title||'Без названия'),source=esc((m.source||'unknown').replaceAll('_',' ')),date=esc(m.collected_at_utc?new Date(m.collected_at_utc).toLocaleString('ru-RU'):(m.date||'Дата неизвестна'));return `<article class="object-card" data-id="${esc(m.sample_id)}"><img loading="lazy" src="${imageUrl(m)}" onerror="this.style.display='none';this.nextElementSibling.style.display='grid'"><div class="image-placeholder" style="display:none;place-items:center;color:#9eacd0;font-size:26px">✦</div><div class="object-info"><b title="${title}">${title}</b><small>${source} · добавлено ${date}</small></div></article>`}
function bindCards(){document.querySelectorAll('.object-card').forEach(el=>el.addEventListener('click',()=>{const m=renderedMaterials.get(el.dataset.id)||materials.find(x=>x.sample_id===el.dataset.id);if(!m)return;if(m.source_page_url)window.open(m.source_page_url,'_blank','noopener');else alert(`${m.title||'Материал'}\n\n${m.description||'Описание отсутствует'}`)}))}
function renderCards(target,items){renderedMaterials=new Map([...renderedMaterials,...items.filter(x=>x.sample_id).map(x=>[x.sample_id,x])]);$(target).innerHTML=items.length?items.map(card).join(''):'<div class="empty">Материалы не найдены.</div>';bindCards()}
function showView(view){document.querySelector('.topbar').classList.toggle('section-view',view!=='overview');document.querySelectorAll('.nav').forEach(b=>b.classList.toggle('active',b.dataset.view===view));['catalog','search','analytics','collection'].forEach(v=>$(v+'-view').classList.toggle('hidden',view!==v));document.querySelector('.hero').classList.toggle('hidden',view!=='overview');$('metrics').classList.toggle('hidden',view!=='overview');document.querySelector('.content-grid').classList.toggle('hidden',view!=='overview');$('page-title').textContent=({overview:'Обзор системы',catalog:'Каталог объектов',search:'Умный поиск',analytics:'Аналитика коллекции',collection:'Сбор данных'})[view];if(view==='catalog'){loadCatalogPage()}}
async function load(){try{const [stats,list]=await Promise.all([get('/api/overview'),get('/api/materials?limit=50&sort=collected_desc')]);materials=list.records||[];$('api-dot').classList.add('ok');$('api-status').textContent='API подключён';$('metric-materials').textContent=stats.materials??materials.length;$('metric-images').textContent=stats.processed_images??'–';$('metric-vectors').textContent=stats.embeddings??0;$('metric-sources').textContent=Object.keys(stats.sources||{}).length;renderCards('recent-grid',[...materials].sort((a,b)=>String(b.collected_at_utc||'').localeCompare(String(a.collected_at_utc||''))).slice(0,6));catalogTotal=list.total??materials.length; renderSources(stats.sources||{});renderBars(stats.sources||{});if(!materials.length)$('recent-grid').innerHTML='<div class="empty">Каталог пока пуст. Сначала соберите материалы из источников.</div>'}catch(e){$('api-dot').classList.remove('ok');$('api-status').textContent='API недоступен';$('recent-grid').innerHTML=`<div class="empty">Не удалось загрузить данные: ${esc(e.message)}. Запустите Backend и проверьте подключение к MongoDB или локальному JSON-каталогу.</div>`;$('search-hint').textContent='Сначала запустите Backend API.'}}
function renderSources(src){const labels={nasa_image_library:'NASA Image Library',nasa_apod:'NASA APOD',esa_hubble:'ESA / Hubble'};$('source-list').innerHTML=Object.entries(src).map(([k,v])=>`<div class="source-row"><span>${esc(labels[k]||k)}</span><strong>${v}</strong></div>`).join('')||'<div class="empty">Нет данных об источниках.</div>'}
function renderBars(src){const entries=Object.entries(src),max=Math.max(1,...entries.map(x=>x[1]));$('analytics-bars').innerHTML=entries.map(([k,v])=>`<div class="bar-row"><span>${esc(k.replaceAll('_',' '))}</span><div class="bar-track"><div class="bar-fill" style="width:${v/max*100}%"></div></div><b>${v}</b></div>`).join('')||'<div class="empty">Пока нет данных для аналитики.</div>'}
document.querySelectorAll('[data-view]').forEach(b=>b.addEventListener('click',()=>showView(b.dataset.view)));document.querySelectorAll('[data-goto]').forEach(b=>b.addEventListener('click',()=>showView(b.dataset.goto)));
$('search-button').addEventListener('click',async()=>{const q=$('semantic-query').value.trim();if(!q)return;$('search-hint').textContent='Поиск...';$('search-results').innerHTML='';try{const data=await get('/api/search/text?q='+encodeURIComponent(q)+'&limit=12');const results=(data.results||[]).map(x=>x.material||x);$('search-hint').textContent=`Найдено результатов: ${results.length}`;renderCards('search-results',results)}catch(e){$('search-hint').textContent=e.message+' Проверьте, что CLIP-векторы рассчитаны и сохранены в MongoDB.'}});
$('semantic-query').addEventListener('keydown',e=>{if(e.key==='Enter')$('search-button').click()});load();

// Data acquisition and collection-wide zero-shot analytics.
const viewIds=['catalog','search','analytics','collection'];
const originalShowView=showView;
showView=function(view){
  originalShowView(view);
  viewIds.forEach(v=>{const el=$(v+'-view');if(el)el.classList.toggle('hidden',view!==v)});
  if(view==='collection')loadSourceSettings();
  if(view==='catalog')loadCatalogPage();
  if(view==='analytics')loadClassificationAnalytics();
};
async function request(path,options={}){const r=await fetch(API+path,{headers:{'Content-Type':'application/json',...(options.headers||{})},...options});if(!r.ok){let d={};try{d=await r.json()}catch{}throw new Error(d.detail||`HTTP ${r.status}`)}return r.json()}
async function loadSourceSettings(){try{const data=await get('/api/sources');$('source-settings').innerHTML=(data.sources||[]).map(s=>`<div class="source-row"><label><input type="checkbox" data-source-enabled="${esc(s.id)}" ${s.enabled?'checked':''}> ${esc(s.name)} <small>${esc(s.type==='rss_atom'?'RSS/Atom':'встроенный адаптер')}</small></label><input aria-label="Лимит ${esc(s.name)}" type="number" min="0" max="1000" value="${Number(s.limit)||0}" data-source-limit="${esc(s.id)}" style="width:90px"></div>`).join('')||'Источники не настроены.'}catch(e){$('source-settings').textContent=e.message}}
async function saveCurrentSources(){
  const old=await get('/api/sources');
  const enabledInputs=[...document.querySelectorAll('[data-source-enabled]')];
  const limitInputs=[...document.querySelectorAll('[data-source-limit]')];
  const sources=(old.sources||[]).map(s=>{
    const enabledInput=enabledInputs.find(el=>el.dataset.sourceEnabled===String(s.id));
    const limitInput=limitInputs.find(el=>el.dataset.sourceLimit===String(s.id));
    if(!enabledInput||!limitInput) throw new Error(`Не найдены элементы настроек источника «${s.name}». Обновите страницу и повторите попытку.`);
    const rawLimit=Number(limitInput.value);
    if(!Number.isFinite(rawLimit)||rawLimit<0) throw new Error(`Некорректный лимит для источника «${s.name}». Укажите число от 0 до 1000.`);
    return {...s,enabled:enabledInput.checked,limit:Math.min(1000,Math.floor(rawLimit))};
  });
  return request('/api/sources',{method:'PUT',body:JSON.stringify({sources})});
}
$('save-sources')?.addEventListener('click',async()=>{try{await saveCurrentSources();$('collection-status').textContent='Настройки сохранены.'}catch(e){$('collection-status').textContent=e.message}});
$('rss-source-add')?.addEventListener('click',async()=>{const name=$('rss-source-name').value.trim(),url=$('rss-source-url').value.trim();try{await request('/api/sources/rss',{method:'POST',body:JSON.stringify({name,url})});$('rss-source-name').value='';$('rss-source-url').value='';await loadSourceSettings();$('collection-status').textContent='RSS/Atom источник добавлен. Укажите лимит и запустите сбор.'}catch(e){$('collection-status').textContent=e.message}});
async function pollJob(jobId,target){for(let i=0;i<600;i++){try{const job=await get('/api/jobs/'+jobId);$(target).textContent=`${job.status}${job.progress?.stage?' · '+job.progress.stage:''}${job.progress?.processed!==undefined?' · обработано '+job.progress.processed:''}${job.error?' · '+job.error:''}`;if(['completed','failed','cancelled'].includes(job.status)){if(target==='classification-job'){$('classify-start').disabled=false;$('classify-force').disabled=false;}const result=job.result||{};if(job.status==='completed'){if(target==='collection-status'&&result.collection_batch_id)localStorage.setItem('spaceAnalyzerLatestBatchId',result.collection_batch_id);$(target).textContent+=' · новых: '+(result.new_count??0)+', уже существовало: '+(result.existing_count??0)+', ошибок источников: '+((result.errors||[]).length);if(target==='collection-status')$('collection-results').innerHTML=`<b>Запрошено:</b> ${Object.values(result.targets||{}).reduce((a,b)=>a+Number(b||0),0)} · <b>получено:</b> ${result.actual?.total??0}<br><b>Новых материалов:</b> ${result.new_count??0}<br><b>Уже были в каталоге:</b> ${result.existing_count??0}<br><b>Сохранение в MongoDB:</b> ${result.mongo_sync?.ok?`успешно, записей: ${result.mongo_sync.stored}, пропущено: ${result.mongo_sync.skipped}`:'недоступна, используется локальный каталог'}<br><b>Ошибки:</b> ${esc((result.errors||[]).map(x=>x.source+': '+x.error).join('; ')||'нет')}<br><b>Batch ID:</b> ${esc(result.collection_batch_id||'–')}<br><b>Zero-shot классификация:</b> ${result.post_processing?.classification?.processed??0} обработано, ${result.post_processing?.classification?.skipped??0} пропущено`;loadClassificationAnalytics();}else if(target==='collection-status')$('collection-results').textContent='Сбор завершился с ошибкой: '+(job.error||'неизвестная ошибка');await load();if(target==='collection-status'){const fresh=(result.new_sample_ids||[]).map(id=>materials.find(m=>m.sample_id===id)).filter(Boolean);renderCards('collection-new-grid',fresh);if(!fresh.length)$('collection-new-grid').innerHTML='<div class="empty">Новые материалы не добавлены. Проверьте причины в результатах сбора.</div>';showView('collection');}if(target==='classification-job')await loadClassificationAnalytics();return}}catch(e){$(target).textContent=e.message;return}await new Promise(r=>setTimeout(r,1500))}}
$('collect-start')?.addEventListener('click',async()=>{const out=$('collection-status');out.textContent='Создание задания...';try{const saved=await saveCurrentSources();const enabled=(saved.sources||[]).filter(s=>s.enabled&&Number(s.limit)>0);if(!enabled.length){out.textContent='Включите хотя бы один источник и задайте лимит больше нуля.';return;}out.textContent='Запуск с лимитами: '+enabled.map(s=>`${s.name}: ${s.limit}`).join(', ');const job=await request('/api/collection/start',{method:'POST',body:JSON.stringify({keywords:[]})});pollJob(job.job_id,'collection-status')}catch(e){out.textContent=e.message}});
async function startClassification(force=false){const out=$('classification-job');out.textContent=force?'Запуск полной повторной классификации...':'Поиск материалов без актуальной классификации...';$('classify-start').disabled=true;$('classify-force').disabled=true;try{const job=await request('/api/classification/catalog?batch_size=2&force='+String(force),{method:'POST'});pollJob(job.job_id,'classification-job')}catch(e){out.textContent=e.message;$('classify-start').disabled=false;$('classify-force').disabled=false}}
$('classify-start')?.addEventListener('click',()=>startClassification(false));
$('classify-force')?.addEventListener('click',()=>{if(confirm('Повторно классифицировать все изображения каталога? Это займёт больше времени.'))startClassification(true)});
async function renderAnalyticsBlock(a, metaId, barsId){const meta=$(metaId),bars=$(barsId);if(!a||!a.available){meta.textContent=a?.reason||'Нет данных';bars.innerHTML='<div class="empty">Аналитика пока недоступна.</div>';return;}meta.textContent=`Классифицировано: ${a.classified||0} / ${a.total||0} · не классифицировано: ${a.unclassified||0}`;const rows=Object.entries(a.classes||{}).sort((x,y)=>y[1]-x[1]);bars.innerHTML=(rows.length?rows.map(([name,count])=>`<div class="bar-row"><span>${esc(name)}</span><div class="bar-track"><div class="bar-fill" style="width:${100*count/Math.max(1,...rows.map(x=>x[1]))}%"></div></div><b>${count}</b></div>`).join(''):'<div class="empty">Классификация ещё не выполнялась.</div>')+`<p class="hint">По источникам: ${Object.entries(a.by_source||{}).map(([k,v])=>`${esc(k)}: ${v}`).join(' · ')||'нет данных'}</p>`;}
async function loadClassificationAnalytics(){try{const a=await get('/api/analytics/classification');await renderAnalyticsBlock(a,'analytics-catalog-meta','analytics-bars');const batchId=localStorage.getItem('spaceAnalyzerLatestBatchId');const b=batchId?await get('/api/analytics/classification?batch_id='+encodeURIComponent(batchId)):await get('/api/analytics/collection/latest');await renderAnalyticsBlock(b,'analytics-batch-meta','analytics-batch-bars')}catch(e){$('analytics-bars').textContent=e.message}}

// Image-to-image search, already supported by the backend endpoint.
document.querySelectorAll('[data-search-mode]').forEach(btn=>btn.addEventListener('click',()=>{
  const mode=btn.dataset.searchMode;document.querySelectorAll('[data-search-mode]').forEach(x=>x.classList.toggle('active',x===btn));
  $('text-search-box').classList.toggle('hidden',mode!=='text');$('image-search-box').classList.toggle('hidden',mode!=='image');
  $('search-hint').textContent=mode==='image'?'Выберите изображение для поиска визуально похожих материалов.':'Введите текстовое описание астрономического объекта.';
}));
$('image-search-button')?.addEventListener('click',async()=>{
  const file=$('search-image-file').files?.[0];if(!file){$('search-hint').textContent='Сначала выберите изображение.';return;}
  if(!file.type.startsWith('image/')){$('search-hint').textContent='Выбранный файл не является изображением.';return;}const form=new FormData();form.append('file',file);$('search-hint').textContent='Поиск похожих изображений...';$('search-results').innerHTML='';
  try{const response=await fetch(API+'/api/search/image?limit=12',{method:'POST',body:form});const data=await response.json();if(!response.ok)throw new Error(data.detail||`HTTP ${response.status}`);const results=(data.results||[]).map(x=>x.material||x);$('search-hint').textContent=`Найдено похожих изображений: ${results.length}`;renderCards('search-results',results);}catch(e){$('search-hint').textContent=e.message;}
});

async function loadCatalogPage(){
  if(catalogLoading)return;catalogLoading=true;
  const size=$('catalog-page-size')?.value||catalogPageSize;catalogPageSize=size;
  const all=size==='all';const limit=all?500:Number(size);const skip=all?0:(catalogPage-1)*limit;
  $('catalog-meta').textContent='Загрузка каталога...';$('catalog-grid').innerHTML='<div class="empty">Загрузка материалов...</div>';
  try{
    let records=[],total=0;
    if(all){let offset=0;while(true){const data=await get(`/api/materials?limit=500&skip=${offset}&sort=collected_desc`);const page=data.records||[];records.push(...page);total=Number(data.total)||records.length;if(!page.length||records.length>=total)break;offset+=page.length;}}
    else{const data=await get(`/api/materials?limit=${limit}&skip=${skip}&sort=collected_desc`);records=data.records||[];total=Number(data.total)||0;}
    catalogTotal=total;renderCards('catalog-grid',records);
    const pages=all?1:Math.max(1,Math.ceil(total/limit));
    $('catalog-meta').textContent=all?`Показано все материалы: ${records.length}`:`Показано ${records.length?skip+1:0}–${Math.min(skip+records.length,total)} из ${total}`;
    $('catalog-page-info').textContent=all?`Все ${total} материалов`:`Страница ${catalogPage} из ${pages}`;
    $('catalog-prev').disabled=all||catalogPage<=1;$('catalog-next').disabled=all||catalogPage>=pages;
  }catch(e){$('catalog-meta').textContent='Не удалось загрузить каталог: '+e.message;$('catalog-grid').innerHTML='<div class="empty">Ошибка загрузки каталога.</div>'}
  finally{catalogLoading=false;}
}
$('catalog-page-size')?.addEventListener('change',()=>{catalogPage=1;loadCatalogPage()});
$('catalog-prev')?.addEventListener('click',()=>{if(catalogPage>1){catalogPage--;loadCatalogPage()}});
$('catalog-next')?.addEventListener('click',()=>{const size=Number(catalogPageSize);if(catalogPage*size<catalogTotal){catalogPage++;loadCatalogPage()}});
setInterval(()=>{if(!$('analytics-view').classList.contains('hidden'))loadClassificationAnalytics()},5000);
$('analytics-view')?.addEventListener('click',()=>loadClassificationAnalytics());
