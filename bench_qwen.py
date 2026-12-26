"""Benchmark the Qwen worker on made-up job adverts with known answers.
make: create a fresh run directory and queue jobs. score RUN_DIR: compare results with the answers."""
import argparse,json,os,random,subprocess,sys,tempfile
from collections import Counter
from pathlib import Path
import qwen_worker as w
N=50
PROMPT="""Read the job advert and return the fields as JSON. Use only what the advert says.
min_years: the smallest number of years of experience that is REQUIRED. 0 if it says none is needed. null if the advert states no required number. Ignore years that are only preferred, and years about the company.
visa_support: "yes" if the employer says it will sponsor a visa or work permit, "no" if it says it will not or that candidates must already have the right to work, "not_stated" otherwise. Relocation help alone is not visa support.
degree: "bachelor", "master" or "not_stated", the lowest degree REQUIRED.
other_language: a language other than English that is REQUIRED, in lower case, or null."""
SCHEMA={"type":"object","additionalProperties":False,"required":["min_years","visa_support","degree","other_language"],"properties":{"min_years":{"type":["integer","null"]},"visa_support":{"type":"string","enum":["yes","no","not_stated"]},"degree":{"type":"string","enum":["bachelor","master","not_stated"]},"other_language":{"type":["string","null"]}}}
YEARS=[(0,"No previous experience is needed."),(0,"Fresh graduates are welcome; 0-2 years of experience."),(1,"You bring at least 1 year of experience with web services."),(2,"Minimum 2 years of professional software experience."),(3,"3+ years of backend experience required."),(5,"You must have five years of hands-on engineering experience."),(None,"5+ years of experience is a plus, but not needed to apply."),(None,"We care about curiosity more than your CV.")]
VISA=[("yes","We sponsor work visas for this role."),("yes","Our team will arrange and pay for your work permit."),("no","We are unable to offer visa sponsorship."),("no","Applicants must already hold the right to work in this country."),("not_stated","We offer a relocation bonus of 2,000."),("not_stated","Tell us in the form whether you would need sponsorship.")]
DEGREE=[("bachelor","A bachelor's degree in computing or a related field is required."),("master","You hold a completed master's degree in a technical subject."),("not_stated","A degree is nice to have but not required."),("not_stated","We do not ask for certificates.")]
LANG=[(None,"Our working language is English."),(None,"German lessons are paid for if you want them."),("german","Fluent German (C1) is mandatory."),("italian","You speak Italian at a professional level; this is required.")]
def cases():
    r=random.Random(7)
    for i in range(N):
        y,v,d,l=(r.choice(x) for x in (YEARS,VISA,DEGREE,LANG))
        lines=[y[1],v[1],d[1],l[1],f"Our company has been building software for {r.randint(8,40)} years.","You will work on APIs, databases and small web tools."]
        r.shuffle(lines)
        yield i,f"Junior Developer at Example Company {i}\n\n"+"\n".join(lines)+"\n",{"min_years":y[0],"visa_support":v[0],"degree":d[0],"other_language":l[0]}
def make():
    runs = w.base() / "benchmarks"
    runs.mkdir(exist_ok=True, mode=0o700)
    run = Path(tempfile.mkdtemp(prefix="run-", dir=runs))
    env = {**os.environ, "QWEN_HOME": str(run)}
    d=run/"inputs"/"bench";d.mkdir(parents=True,mode=0o700)
    (d/"prompt.txt").write_text(PROMPT);(d/"schema.json").write_text(json.dumps(SCHEMA))
    truth={}
    for i,text,answer in cases():
        f=d/f"ad{i:02}.txt";f.write_text(text)
        out=subprocess.run([sys.executable,w.__file__,"add","--kind","bench","--prompt",d/"prompt.txt","--schema",d/"schema.json","--input",f],capture_output=True,text=True,check=True,env=env).stdout
        truth[next(t for t in out.replace(":"," ").split() if t.startswith("bench-"))]=answer
    w.save(d/"truth.json", truth)
    print(run)
def score(run):
    truth=json.loads((run/"inputs/bench/truth.json").read_text());ok=Counter();secs=[];tries=Counter();done=0;exact=0
    for i,want in truth.items():
        f=run/"out"/i/"result.json"
        if not f.exists():print("no result:",i);continue
        r=json.loads(f.read_text());done+=1;secs.append(r["seconds"]);tries[r["attempts"]]+=1
        got=dict(r["data"]);got["other_language"]=(got["other_language"] or "").lower() or None
        wrong={k:(got[k],v) for k,v in want.items() if got[k]!=v};exact+=not wrong
        for k in want:ok[k]+=k not in wrong
        if wrong:print("wrong:",i,{k:f"got {a}, expected {b}" for k,(a,b) in wrong.items()})
    secs.sort();print(f"valid results {done}/{len(truth)} | all four fields right {exact}/{done} | attempts {dict(tries)}")
    if done:print({k:f"{v}/{done}" for k,v in ok.items()},f"| seconds median {secs[done//2]:.1f}, slowest {secs[-1]:.1f}")
if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("make")
    commands.add_parser("score").add_argument("run", type=Path)
    args = parser.parse_args()
    if args.command == "make":
        make()
    else:
        score(args.run)
