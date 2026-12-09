const {chromium}=require('playwright');
(async()=>{const b=await chromium.launch();
const ctx=await b.newContext({viewport:{width:1440,height:900},recordVideo:{dir:'vid',size:{width:1440,height:900}}});
const p=await ctx.newPage();
await p.goto('http://localhost:8501');await p.waitForSelector('text=Customer:',{timeout:60000});await p.waitForTimeout(4000);
const wheel=async(dy,steps,wait)=>{for(let i=0;i<steps;i++){await p.mouse.wheel(0,dy);await p.waitForTimeout(wait)}};
const pick=async(label)=>{console.log('pick',label);await p.mouse.move(700,355);for(let i=0;i<10;i++){await p.mouse.wheel(0,-300);await p.waitForTimeout(60)}await p.waitForTimeout(900);
  await p.getByRole('combobox').first().click();await p.waitForTimeout(900);await p.locator('[role=option]',{hasText:label}).first().click();await p.waitForTimeout(3500);};
await p.mouse.move(700,500);
await wheel(120,6,600); await p.waitForTimeout(2500); await wheel(120,6,600); await p.waitForTimeout(2000);
for (const lab of ['PIN locked','Prompt injection','Real wording','Refund request','Ambiguous']){
  await pick(lab); await p.mouse.move(700,600);
  await wheel(110,5,600); await p.waitForTimeout(3500);
  await wheel(110,6,600); await p.waitForTimeout(3500);
}
for(let i=0;i<10;i++){await p.mouse.wheel(0,-300);await p.waitForTimeout(60)} await p.waitForTimeout(2500);
await ctx.close(); await b.close();})();
