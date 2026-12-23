"""Render a disposable copy in headless Chrome with an isolated test profile."""
from argparse import ArgumentParser
from pathlib import Path
import re
from shutil import which
import subprocess
from tempfile import NamedTemporaryFile,TemporaryDirectory

CHECKS = r"""
<script>
(async()=>{
 const must=(x,why)=>{if(!x)throw new Error(why)};
 const press=key=>document.dispatchEvent(new KeyboardEvent("keydown",{key,cancelable:true}));
 const report=document.createElement("p");document.body.prepend(report);
 try{
  await document.fonts.ready;
  must(requested("#missing-film")===0,"unknown bookmark");
  must(current===1 && films[current].film===location.hash.slice(1),"direct link");
  for(const [index,film] of films.entries()){
   buttons[index].click();
   must(requested("#"+film.film)===index && location.hash==="#"+film.film,"bookmark "+index);
   must(current===index && buttons[index].hasAttribute("aria-current"),"activation "+index);
   must(!shown && id("result").hidden,"spoiler "+index);
   must(document.documentElement.scrollWidth<=innerWidth,"overflow "+index);
   must(id("file").href===movie.src,"file "+index);
   await new Promise((resolve,reject)=>{
     if(movie.readyState>=1)return resolve();
     movie.addEventListener("loadedmetadata",resolve,{once:true});
     movie.addEventListener("error",()=>reject(new Error("source "+index)),{once:true});
   });
   must(!movie.error && movie.videoHeight===film.height,"dimensions "+index);
   must(Math.abs(movie.duration-film.seconds)<.05,"duration "+index);
   must(buttons[index].querySelector("img").naturalWidth>0,"cover "+index);
   press("s");must(movie.playbackRate===.5,"speed");
   press("ArrowRight");must(movie.currentTime>4.9,"seek");
   press("ArrowLeft");must(movie.currentTime<.05,"rewind");
   for(let i=0;i<film.options.length;i++){
     press(String(i+1));must(voted.get(index)===i,"vote "+index);
   }
   press("r");must(shown && !id("result").hidden,"reveal "+index);
   must(id("options").children[film.correct].classList.contains("correct"),"solution "+index);
   must(id("outcome").textContent===film.reveal,"caption "+index);
   press("r");must(!shown,"hide "+index);
  }
  must(id("next").disabled,"program end");
  press("p");must(current===films.length-2,"previous film");
  press("n");must(current===films.length-1,"next film");
  press("?");must(id("keys").open,"help open");id("close").click();
  must(!id("keys").open,"help close");
  report.textContent="THEATRE PASS "+films.length;
 }catch(e){report.textContent="THEATRE FAILED "+e.message}
})()
</script>
"""


def run(path,width,height,browser=None):
    browser = browser or which("google-chrome") or which("chromium")
    if not browser:
        raise RuntimeError("Use --browser to supply a Chromium executable")
    content = path.read_text()
    bookmark = "#Graduation_Day" if '"film":"Graduation_Day"' in content else "#The_Comeback"
    if content.count("</body>")!=1:
        raise ValueError("Unknown film room template")
    with TemporaryDirectory() as profile,NamedTemporaryFile(
            suffix=".html",dir=path.parent,mode="w",prefix="olympics-rehearsal-") as page:
        page.write(content.replace("</body>",CHECKS+"</body>"))
        page.flush()
        task = subprocess.run([browser,"--headless","--no-first-run","--disable-extensions",
            "--disable-background-networking","--disable-component-update","--disable-default-apps",
            "--disable-sync","--no-default-browser-check","--disable-gpu","--disable-dev-shm-usage",
            "--user-data-dir="+profile,"--window-size="+str(width)+","+str(height),
            "--virtual-time-budget=18000","--dump-dom",Path(page.name).resolve().as_uri()+bookmark],
            capture_output=True,text=True,timeout=150)
        test = re.search(r"<p>THEATRE (PASS|FAILED) ([^<>]+)</p>",task.stdout)
        if task.returncode or test is None or test[1]!="PASS":
            raise AssertionError(test[0] if test else "No positive test result. "+task.stderr[-300:])
        print(f"{width} × {height}   {test[2]} verified local movies and controls")


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("file",type=Path)
    p.add_argument("--browser")
    args = p.parse_args()
    for width,height in [(1440,900),(1280,720),(390,844)]:
        run(args.file,width,height,args.browser)
