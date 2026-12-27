/** 生成评测工作簿。默认读写本项目的 结果/回归200，可传入其他同结构的结果目录。 */
import fs from 'node:fs/promises';
import {homedir, tmpdir} from 'node:os';
import {dirname, join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {createRequire} from 'node:module';
import {execFileSync} from 'node:child_process';
import assert from 'node:assert/strict';

const project = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const dir = resolve(process.argv[2] ?? join(project, '结果', '回归200'));
const runtime = join(homedir(), '.cache/codex-runtimes/codex-primary-runtime/dependencies');
const pkg = join(homedir(), '.codex/plugins/cache/openai-primary-runtime/spreadsheets');
const version = (await fs.readdir(pkg)).sort((a,b)=>b.localeCompare(a,'en',{numeric:true}))[0];
const checks = join(pkg, version, 'skills/spreadsheets/container_tools');
const read = async name => fs.readFile(join(dir, name), 'utf8');
const rows = (await read('逐题结果.jsonl')).split(/\r?\n/).filter(x=>x.trim()).map(x=>JSON.parse(x));
const scores = JSON.parse(await read('成绩.json'));
const plan = JSON.parse(await read('选择.json'));
const refMethod = plan.次对照 ?? 'F5历史';
const refTitle = plan.次对照简称 ?? 'F5';
const names = plan.展示 ?? [...plan.方法, refMethod];
assert(names.includes(refMethod));
const favorite = plan.开发首选;
const n = rows.length;
const len = names.length;
assert(n > 0 && names.includes('A3') && plan.方法.includes(favorite));
assert.equal(new Set(names).size, len);
assert.deepEqual(new Set(names), new Set(Object.keys(scores)));
assert.equal(new Set(rows.map(row => row.id)).size, n);
if (!process.argv[2] || dir === join(project, '结果', '回归200') || plan.次对照) {
  assert.equal(n, 200);
  assert.deepEqual(new Set(rows.map(r=>r.id)),new Set(Array.from({length:200},(_,i)=>'F'+String(i+1).padStart(3,'0'))));
}

// 先直接按路径集合核对逐题记录，防止未评分、漏掉模型或错列。
const lines = paths => {
  assert(paths.length && paths.length===new Set(paths).size && paths.every(p=>p && !/[\r\n]/.test(p)));
  return paths.join('\n');
};
const answerType = r => r.g.length === 1 ? '单项' : '多项';
const flag = (r,k) => r.flags.includes(k) ? '是' : '否';
const records = rows.map(r=>{
  assert(r.id && r.input && r.flags.includes(answerType(r)));
  assert.deepEqual(new Set(Object.keys(r.models)), new Set(names));
  const values = [r.id, r.input, lines(r.g), answerType(r)];
  for (const m of names) {
    const {pred,verdict,miss,extra}=r.models[m];
    assert.deepEqual(new Set(miss),new Set(r.g.filter(p=>!pred.includes(p))));
    assert.deepEqual(new Set(extra),new Set(pred.filter(p=>!r.g.includes(p))));
    assert.equal(verdict,miss.length ? (extra.length ? '错选' : '漏选') : (extra.length ? '多选' : '全对'));
    values.push(lines(pred), verdict);
  }
  return values.concat(flag(r,'新组合'),flag(r,'排除疑似近似'));
});
const letters = i => i>26 ? letters(Math.floor((i-1)/26))+letters((i-1)%26+1) : String.fromCharCode(64+i);
const output = i=>letters(6+2*i), result=i=>letters(7+2*i);
const combo = output(len), retained = result(len);
const last = n+6, bottom = 7+len, header2 = bottom+4, end = header2+len;
const target = join(dir,'模型评测'+n+'题.xlsx');
const tmp = await fs.mkdtemp(join(tmpdir(),'migu-xlsx-'));
try {
  await fs.symlink(join(runtime, 'node/node_modules'), join(tmp, 'node_modules'));
  const {Workbook,SpreadsheetFile} = await import(createRequire(join(tmp,'run.cjs')).resolve('@oai/artifact-tool'));
  const book=Workbook.create();
  const summary=book.worksheets.add('成绩汇总'), detail=book.worksheets.add('逐题对照');
  const blue='#233B50', slate='#336B87', faint='#F3F7FA', line='#C6D8E3', ink='#25323D';
  const font=(color=ink,bold=false,size=10)=>({name:'Helvetica Neue',size,color,bold});
  function init(sheet, title, right, down) {
    sheet.showGridLines=false;
    const area=sheet.getRange('A2:'+right+down);
    area.format.verticalAlignment='center';
    area.format.font=font();
    area.format.rowHeight=14;
    sheet.getRange('A2').format.columnWidth=2.83203125;
    sheet.getRange('B2:B3').values=[[title],[sheet.name]];
    const top=sheet.getRange('B2:'+right+'2');
    top.format.rowHeight=23;
    top.format.borders={bottom:{style:'thin',color:line}};
    top.format.font=font(blue,true,14);
    top.format.horizontalAlignment='left';
    sheet.getRange('B3').format.font=font(slate,true);
    sheet.getRange('B4').format.rowHeight=6;
  }
  const sum = r=>summary.getRange(r), item = r=>detail.getRange(r);
  function heading(range,values) {
    range.values=[values];
    range.format.fill=blue;
    range.format.font=font('#FFFFFF',true);
    range.format.horizontalAlignment='center';
    range.format.borders={insideVertical:{style:'thin',color:'#FFFFFF'}};
  }
  function section(row,title) {
    sum('A'+row).values=[['x']];
    sum('A'+row).format.font=font(line);
    sum('B'+row).values=[[title]];
    const bar=sum('B'+row+':M'+row);
    bar.format.fill='#E0ECF2';
    bar.format.font=font(blue,true);
    bar.format.borders={preset:'outside',style:'thin',color:line};
    sum('B'+(row+1)).format.rowHeight=6;
  }
  const setWidth=(sheet,letter,px)=>{sheet.getRange(letter+'2').format.columnWidthPx=px};
  const sourceCols=['题号','完整原话','正确路径','题型',...names.flatMap(m=>[m+' 输出',m+' 判定']),'新组合','排除近似后保留'];
  init(detail,'每道题的原话、正确路径与模型输出',retained,last);
  item('B5').values=[['逐题结果.jsonl 提供原话、路径和判定。每条路径单独一行。筛选判定列可查看各方法的错题。']];
  item('B5').format.font={...font(slate),italic:true};
  const safeText=x=>x.startsWith('=') ? "'"+x : x;
  const body=item('B7:'+retained+last);
  body.setNumberFormat('@');
  body.values=records.map(row=>row.map(safeText));
  body.format.wrapText=true;
  body.format.horizontalAlignment='left';
  heading(item('B6:'+retained+'6'),sourceCols);
  const table=detail.tables.add('B6:'+retained+last,true,'ModelResults');
  table.showFilterButton=true;
  item('B7:B'+last).format.font=font(slate,true);
  item('D7:D'+last).format.font=font(blue,true);
  item('E7:E'+last).format.horizontalAlignment='center';
  item(combo+'7:'+retained+last).format.horizontalAlignment='center';
  const widths=[73,236,252,72,...names.flatMap(m=>[250,Math.max(105,Math.ceil(units(m)*14)+62)]),90,143];
  widths.forEach((px,i)=>setWidth(detail,letters(i+2),px));
  function units(s) {return Array.from(s).reduce((z,c)=>z+(/[^\x00-\x7F]/.test(c) ? 1 : 0.58),0)}
  const wrapLines=(s,px)=>s.split('\n').reduce((v,t)=>v+Math.max(1,Math.ceil(units(t)*14.7/(px-14))),0);
  for(const [i,row] of records.entries()) {
    const r=i+7;
    const band=item('B'+r+':'+retained+r);
    band.format.fill=i%2 ? faint : '#FFFFFF';
    band.format.rowHeight=Math.min(408,14*Math.max(...row.map((x,j)=>wrapLines(x,widths[j]))));
    item('D'+r).format.fill=i%2?'#E1EDF3':'#ECF4F8';
  }
  for(const [idx,m] of names.entries()) {
    const a=output(idx), b=result(idx);
    if(m===favorite) item(a+'6:'+b+'6').format.fill=slate;
    const verdict=item(b+'7:'+b+last);
    verdict.format.horizontalAlignment='center';
    verdict.format.font=font('#475E69');
    for(const [v,fill,color] of [['漏选','#FFF1CF','#815000'],['多选','#F9E8D9','#904505'],['错选','#FCE4E5','#9A3037']]) {
      verdict.conditionalFormats.add('containsText',{text:v,format:{fill,font:{color,bold:true}}});
    }
  }
  detail.freezePanes.freezeRows(6);
  detail.freezePanes.freezeColumns(5);

  init(summary,plan.表名 ?? '咪咕意图识别模型评测（11月26日回归集）','M',end+10);
  [plan.次对照?145:110,83,82,85,100,96,99,97,99,100,100,plan.次对照?150:112].forEach((w,i)=>setWidth(summary,letters(i+2),w));
  const region=c=>"'逐题对照'!$"+c+'$7:$'+c+'$'+last;
  const type=region('E'), newMix=region(combo), clean=region(retained);
  const counts=['全部题数','单项','多项','新组合','排除近似后','开发首选'];
  const totals=['=COUNTA('+region('B')+')','=COUNTIFS('+type+',D5)','=COUNTIFS('+type+',F5)','=COUNTIFS('+newMix+',"是")','=COUNTIFS('+clean+',"是")'];
  for (const [i,label] of counts.entries()) {
    const l=sum(letters(2+2*i)+'5'), v=sum(letters(3+2*i)+'5');
    l.values=[[label]];
    l.format.font=font(blue,true);
    l.format.fill='#E0ECF2';
    l.format.horizontalAlignment='center';
    v.format.fill=faint;
    v.format.font=font(blue,true);
    if(i===5) {
      v.values=[[favorite]];
      v.format.horizontalAlignment='center';
    } else {
      v.formulas=[[totals[i]]];
      v.setNumberFormat('#,##0');
      v.format.horizontalAlignment='right';
    }
  }
  sum('B6').format.rowHeight=6;
  heading(sum('B7:M7'),['方法','全对题数','准确率','单项全对','单项准确率','多项全对','多项准确率','多项有漏','单项多选','较A3改对','较A3改错','较A3净增']);
  section(bottom+2,plan.次对照 ? '错误类型与分组准确率  ·  对照方法为'+refMethod : '错误类型、分组准确率与 F5 历史对照');
  heading(sum('B'+header2+':M'+header2),['方法','仅漏选','仅多选','错选','错误合计','新组合全对','新组合准确率','去近似全对','去近似准确率','较'+refTitle+'改对','较'+refTitle+'改错','较'+refTitle+'净增']);
  sum('B8:B'+bottom).values=names.map(m=>[m]);
  const rates=(x,den)=>'=IFERROR('+x+'/$'+den+'$5,"n.a.")';
  function compare(v,ref,r) {
    const base=region(result(names.indexOf(ref)));
    return ['=COUNTIFS('+v+',"全对",'+base+',"<>全对")','=COUNTIFS('+v+',"<>全对",'+base+',"全对")','=K'+r+'-L'+r];
  }
  const primary=[], secondary=[];
  for (const [i,m] of names.entries()) {
    const r=8+i, t=header2+1+i, v=region(result(i)), p=region(output(i));
    const by=(col,tag,verdict='全对')=>'COUNTIFS('+col+',"'+tag+'",'+v+',"'+verdict+'")';
    primary.push(['=COUNTIFS('+v+',"全对")',rates('C'+r,'C'),'='+by(type,'单项'),rates('E'+r,'E'),'='+by(type,'多项'),rates('G'+r,'G'),
      '='+by(type,'多项','漏选')+'+'+by(type,'多项','错选'),
      '=SUMPRODUCT(('+type+'="单项")*(LEN('+p+')>LEN(SUBSTITUTE('+p+',CHAR(10),""))))',...compare(v,'A3',r)]);
    secondary.push(['=B'+r,...['漏选','多选','错选'].map(label=>'=COUNTIFS('+v+',"'+label+'")'),
      '=SUM(C'+t+':E'+t+')','='+by(newMix,'是'),rates('G'+t,'I'),'='+by(clean,'是'),rates('I'+t,'K'),...compare(v,refMethod,t)]);
  }
  sum('C8:M'+bottom).formulas=primary;
  sum('B'+(header2+1)+':M'+end).formulas=secondary;
  for (const [first,stop,ratios] of [[8,bottom,['D','F','H']],[header2+1,end,['H','J']]]) {
    const area=sum('C'+first+':M'+stop);
    area.format.horizontalAlignment='right';
    area.setNumberFormat('#,##0');
    sum('M'+first+':M'+stop).setNumberFormat('+#,##0;-#,##0;0');
    sum('B'+first+':B'+stop).format.horizontalAlignment='left';
    for(const c of ratios) sum(c+first+':'+c+stop).setNumberFormat('0.0%');
    for(const [i,m] of names.entries()) {
      const r=first+i;
      if(i%2) sum('B'+r+':M'+r).format.fill=faint;
      if(m==='A3' || m===refMethod) sum('B'+r).format.font=font(slate,true);
      if(m===favorite) {
        const row=sum('B'+r+':M'+r);
        row.format.fill='#E1EFF5';
        row.format.font=font(blue,true);
      }
    }
    const change=sum('M'+first+':M'+stop);
    change.conditionalFormats.add('cellIs',{operator:'lessThan',formula:0,format:{font:{color:'#9A3037',bold:true}}});
    change.conditionalFormats.add('cellIs',{operator:'greaterThan',formula:0,format:{font:{color:'#106A58',bold:true}}});
  }
  sum('D8:D'+bottom).format.font=font(blue,true);
  section(end+2,'评分口径与对照组');
  const notes=[
    ['整题判分','正确路径与输出路径完全一致才算全对，顺序不限。仅漏选、仅多选、错选互斥。错选指既漏掉正确路径，又选了其他路径。'],
    ['两类错误','“多项有漏”统计至少漏掉一条正确路径的多项题。“单项多选”统计输出两条及以上路径的单项题。两项都按题计数。'],
    ['对照组',plan.次对照 ? '上表与 A3 比，下表与上轮三路比。改对和改错按同一题统计。原 200 题已分析过，成绩只代表本批题。' : plan.对照说明 ?? 'A3 和关键词（A0）为本次复跑结果。F5历史沿用此前保存的输出。改对指对照组答错、本方法答对，改错则相反。'],
    ['分组',plan.分组说明 ?? '新组合指每条路径都在训练集中出现过、但组合未出现过的多项题。去近似指排除与原训练集、现训练集或开发集疑似近似的题。'],
    ['方法',plan.次对照 ? '蓝色行是测试前选定的联合版。复核联合把复核后训练的分类器与千问 4B 合用。4B 三列是同一模型的三种问法。' : plan.方法说明 ?? [names.includes('候选')?'候选采用三路融合。':'',names.includes('Qwen')?'Qwen 使用 Qwen3 重排。':'','开发首选由开发集成绩确定。'].join('')],
    ['数据来源','开发首选来自选择.json。汇总按逐题对照表中的判定和路径计算，并与成绩.json 核对。']
  ];
  sum('B'+(end+4)+':C'+(end+9)).values=notes;
  sum('B'+(end+4)+':B'+(end+9)).format.font=font(slate,true);
  sum('C'+(end+4)+':C'+(end+9)).format.horizontalAlignment='left';

  // 从独立评分文件复核所有汇总列，含相对两个基线的精确改对、改错题号。
  const ratio=([a,b])=>b?a/b:'n.a.';
  const expected=names.map(m=>{
    const x=scores[m], errors=x.互斥判定;
    function diff(key,ref) {
      const d=x[key], ok=(q,k)=>q.models[k].verdict==='全对';
      assert.deepEqual(rows.filter(q=>ok(q,m)&&!ok(q,ref)).map(q=>q.id),d.改对);
      assert.deepEqual(rows.filter(q=>!ok(q,m)&&ok(q,ref)).map(q=>q.id),d.改错);
      return [d.改对.length,d.改错.length,d.净增];
    }
    return [
      [m,...['总计','单项','多项'].flatMap(k=>[x[k][0],ratio(x[k])]),x.多项有漏[0],x.单项多选[0],...diff('对A3','A3')],
      [m,...['漏选','多选','错选'].map(k=>errors[k]??0),n-x.总计[0],...['新组合','排除疑似近似'].flatMap(k=>[x[k][0],ratio(x[k])]),...diff('对'+refTitle,refMethod)]
    ];
  });
  book.recalculate();
  const audit={};
  for(const [i,pair] of expected.entries()) for(const [j,values] of pair.entries()) {
    const r=i+(j?header2+1:8);
    const actual=sum('B'+r+':M'+r).values[0];
    values.forEach((v,k)=>{
      const ref=letters(k+2)+r;
      assert(actual[k]===v || Math.abs(actual[k]-v)<1e-12, names[i]+' '+ref+' '+actual[k]+' ≠ '+v);
      audit[ref]=v;
    });
  }
  for(const [i,k] of ['总计','单项','多项','新组合','排除疑似近似'].entries()) {
    const ref=letters(i*2+3)+'5';
    audit[ref]=scores.A3[k][1];
    assert.equal(sum(ref).values[0][0],audit[ref]);
  }
  const tableCheck=await book.inspect({kind:'table',range:'成绩汇总!B7:M'+bottom,include:'values,formulas',tableMaxRows:4,tableMaxCols:12,maxChars:1000});
  assert(tableCheck.ndjson);
  const scan=await book.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!',options:{useRegex:true,maxResults:5}});
  assert(!/#REF!|#DIV\/0!|#VALUE!|#NAME\?|#N\/A|#NUM!|#NULL!|#SPILL!|#CALC!/.test(scan.ndjson));
  if(process.env.MIGU_PREVIEW_DIR) {
    const preview=process.env.MIGU_PREVIEW_DIR;
    await fs.mkdir(preview,{recursive:true});
    for(const [sheetName,range] of [['成绩汇总','A1:M'+(end+9)],['逐题对照','A1:I'+Math.min(last,12)]]) {
      const image=await book.render({sheetName,range,scale:1,format:'png'});
      await fs.writeFile(join(preview,sheetName+'.png'),new Uint8Array(await image.arrayBuffer()));
    }
  }
  const saved=join(tmp,'results.xlsx');
  await (await SpreadsheetFile.exportXlsx(book)).save(saved);
  const python=(args,data)=>execFileSync(join(runtime,'python/bin/python3'),args,{encoding:'utf8',input:JSON.stringify(data)});
  const roles=['--print-output','成绩汇总','--print-input','逐题对照'];
  const run=(file,...args)=>{python([join(checks,file+'.py'),saved,...args]);};
  run('set_default_font','--middle',...roles);
  run('check_style','--middle',...roles,'--title','成绩汇总!B2:M2','--title','逐题对照!B2:'+retained+'2','--gutter','成绩汇总!A','--gutter','逐题对照!A');
  run('check_formulas','--direct-link','成绩汇总!B'+(header2+1)+':B'+end);
  run('check_worksheet_order');
  // 核验最终压缩包，避免导出时丢失表头、冻结窗格、完整原话、路径或公式缓存。
  python(['-c',String.raw`
import json, math, sys, zipfile, xml.etree.ElementTree as ET
data=json.load(sys.stdin)
with zipfile.ZipFile(sys.argv[1]) as z:
    xml=lambda name: ET.fromstring(z.read('xl/'+name+'.xml'))
    a,b=xml('worksheets/sheet1'),xml('worksheets/sheet2')
    pane=b.find('.//{*}pane')
    assert pane.get('state')=='frozen' and pane.get('topLeftCell')=='F7'
    table=xml('tables/table1')
    assert table.find('{*}autoFilter').get('ref')==data['area']
    assert [col.get('name') for col in table.find('{*}tableColumns')]==data['headers']
    assert len(b.findall('{*}conditionalFormatting'))>=data['models']
    strings=[''.join(x.itertext()) for x in xml('sharedStrings')] if 'xl/sharedStrings.xml' in z.namelist() else []
    def cells(sheet):
        out={}
        for x in sheet.findall('.//{*}c'):
            v=x.findtext('{*}v')
            if v is None:continue
            kind=x.get('t','n')
            out[x.get('r')]=strings[int(v)] if kind=='s' else float(v) if kind=='n' else v
        return out
    summary,detail=cells(a),cells(b)
    for ref,v in data['audit'].items():
        ok=summary[ref]==v if isinstance(v,str) else math.isclose(summary[ref],v,abs_tol=1e-12)
        assert ok,ref
    for i,row in enumerate([data['headers'],*data['rows']],6):
        for col,v in zip(data['columns'],row,strict=True):
            ref=col+str(i)
            assert detail[ref]==v,ref
`,saved],{area:'B6:'+retained+last,models:len,headers:sourceCols,rows:records,columns:sourceCols.map((_,i)=>letters(i+2)),audit});
  await fs.copyFile(saved,target,fs.constants.COPYFILE_EXCL);
  console.log('完成',n,'题、',len,'个版本的逐格复核，汇总与成绩一致。');
  console.log(target);
} finally {
  await fs.rm(tmp,{recursive:true,force:true});
}
