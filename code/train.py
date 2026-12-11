"""Train a LoRA adapter with fresh or reused GSM8K rollouts."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import json
import random
import time
from decimal import Decimal
from kernels import clipped_grpo_loss, independent_coefficients, verify
from prepare import (
    ANSWERS_PER_TASK, ARMS, BANK_TASKS, ROOT, TEST_ANSWERS, TEST_SEED,
    check_questions, check_splits, load_dataset,
)

MODEL_ID = 'Qwen/Qwen2.5-1.5B-Instruct'
MODEL_REVISION = '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
RESPONSE_CAP = 1024
TEMPERATURE = 0.8
LORA_RANK = 8
LORA_ALPHA = 16
LEARNING_RATE = 0.0001

class ResourceStop(RuntimeError): pass


class Runner:
    def __init__(self,args):
        self.started=time.perf_counter();self.args=args
        self.out=ROOT/'workspace/runs'/args.name;self.out.mkdir(parents=True,exist_ok=False)
        self.log=(self.out/'responses.jsonl').open('x',encoding='utf-8')
        self.splits=check_splits()
        self.data=load_dataset()
        check_questions(self.splits,self.data)
        _,self.uses,problems=ARMS[args.arm]
        self.planned_banks=problems//BANK_TASKS
        self.write('config.json',dict(
            model=MODEL_ID,revision=MODEL_REVISION,response_cap=RESPONSE_CAP,
            temperature=TEMPERATURE,lora_rank=LORA_RANK,lora_alpha=LORA_ALPHA,
            adapter_dtype='float32',backbone_dtype='bfloat16',weight_decay=0,
            B=BANK_TASKS,G=ANSWERS_PER_TASK,learning_rate=LEARNING_RATE,
            arm=args.arm,seed=args.seed,K=self.uses,gpu_seconds=args.gpu_seconds,
            target_problems=problems,target_updates=self.planned_banks*self.uses,
        ))
        self.order=list(self.splits['training_ids'])
        random.Random(args.seed).shuffle(self.order)
        self.write('panels.json',{'training':self.order,'test':self.splits['test_ids']})
        self.seen_problems=set()
        self.fresh_responses=0
        self.training_tokens=0
        import torch
        from transformers import AutoTokenizer,AutoModelForCausalLM,GenerationConfig,StoppingCriteria,StoppingCriteriaList
        from peft import get_peft_model,LoraConfig
        self.torch=torch
        if not torch.cuda.is_available():raise RuntimeError('CUDA GPU required')
        torch.manual_seed(args.seed)
        torch.set_num_threads(8);torch.use_deterministic_algorithms(True)
        torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True);torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.matmul.allow_tf32=False
        source=os.environ.get('NLP_MODEL_PATH',MODEL_ID)
        self.tokenizer=AutoTokenizer.from_pretrained(source,revision=MODEL_REVISION)
        base=AutoModelForCausalLM.from_pretrained(source,revision=MODEL_REVISION,torch_dtype=torch.bfloat16,
                                               attn_implementation='sdpa').to('cuda')
        self.model=get_peft_model(base,LoraConfig(r=LORA_RANK,lora_alpha=LORA_ALPHA,lora_dropout=0,
                                    target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
        self.params=[p for p in self.model.parameters() if p.requires_grad]
        for p in self.params:p.data=p.data.to(dtype=torch.float32)
        self.model.eval()
        self.optimizer=torch.optim.AdamW(self.params,lr=LEARNING_RATE,betas=(.9,.999),
                                         eps=1e-8,weight_decay=0,foreach=False,fused=False)
        self.pad=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
        eos=base.generation_config.eos_token_id
        self.eos={eos} if isinstance(eos,int) else set(eos)
        self.generation=GenerationConfig(do_sample=True,temperature=TEMPERATURE,top_p=1.,top_k=0,
            max_new_tokens=RESPONSE_CAP,pad_token_id=self.pad,eos_token_id=list(self.eos),use_cache=True)
        self.updates=0
        owner=self
        class Guard(StoppingCriteria):
            def __call__(self,input_ids,scores,**kwargs):
                return owner.expired()
        self.stoppers=StoppingCriteriaList([Guard()])

    def write(self,name,data):
        (self.out/name).write_text(json.dumps(data,indent=2)+'\n')

    def expired(self):return time.perf_counter()-self.started>=self.args.gpu_seconds

    def guard(self):
        if self.expired():raise ResourceStop('Run time limit reached')

    def prompt(self,index):
        question=self.data[index]['question']
        return self.tokenizer.apply_chat_template([
            {'role':'system','content':'You are a careful math assistant.'},
            {'role':'user','content':question+'\nSolve the problem carefully. End with exactly one line: #### <number>'}],
            tokenize=True,add_generation_prompt=True)

    def sample(self,index,n,seed,label):
        self.guard()
        torch=self.torch
        torch.manual_seed(seed)
        prompt=self.prompt(index);ids=torch.tensor([prompt]*n,device='cuda')
        self.model.eval();torch.cuda.synchronize()
        with torch.inference_mode():
            ys=self.model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),
                                   generation_config=self.generation,stopping_criteria=self.stoppers)
        torch.cuda.synchronize();rows=[]
        gold=Decimal(self.data[index]['answer'].rsplit('####',1)[1].strip().replace(',',''))
        for j,y in enumerate(ys[:,len(prompt):].tolist()):
            end=next((k+1 for k,v in enumerate(y) if v in self.eos),None)
            tokens=y[:end] if end is not None else y
            complete=end is not None
            cap=not complete and len(tokens)==RESPONSE_CAP
            text=self.tokenizer.decode(tokens,skip_special_tokens=True)
            correct=verify(text,gold,truncated=cap) if complete or cap else None
            r=dict(task_id=f'train/{index}',seed=seed,sample_index=j,label=label,text=text,
                   token_ids=tokens,tokens=len(tokens),censored=cap,
                   termination='eos' if complete else 'cap' if cap else 'administrative',
                   correct=correct)
            self.log.write(json.dumps(r)+'\n');self.log.flush();rows.append(r)
        if label=='train':
            self.seen_problems.add(index)
            self.fresh_responses+=len(rows)
            self.training_tokens+=sum(r['tokens'] for r in rows)
        if any(r['correct'] is None for r in rows):raise ResourceStop('Incomplete group: no advantage/update')
        return rows

    def logps(self,prompt,rows):
        torch=self.torch;seq=[prompt+r['token_ids'] for r in rows];width=max(map(len,seq))
        ids=torch.full((len(seq),width),self.pad,dtype=torch.long,device='cuda')
        attention=torch.zeros_like(ids);mask=torch.zeros((len(seq),width-1),device='cuda')
        for i,s in enumerate(seq):
            ids[i,:len(s)]=torch.tensor(s,device='cuda');attention[i,:len(s)]=1
            mask[i,len(prompt)-1:len(s)-1]=1
        logits=self.model(input_ids=ids,attention_mask=attention,use_cache=False).logits[:,:-1].float()
        logits=logits/TEMPERATURE
        # Stable token-row CE, preserved from p059_stable_likelihood.
        lp=-torch.nn.functional.cross_entropy(logits.reshape(-1,logits.shape[-1]),
                    ids[:,1:].reshape(-1),reduction='none').reshape(mask.shape)
        return lp*mask,mask

    def collect(self,bank_index):
        groups=[]
        first=bank_index*BANK_TASKS
        for b in range(BANK_TASKS):
            index=self.order[first+b]
            rows=self.sample(index,ANSWERS_PER_TASK,self.args.seed*100000+bank_index*10+b,'train')
            rewards=[int(r['correct']) for r in rows]
            advantages=independent_coefficients(rewards)
            with self.torch.no_grad():
                for off in range(0,len(rows),2):
                    lp,mask=self.logps(self.prompt(index),rows[off:off+2])
                    for row,l,m in zip(rows[off:off+2],lp,mask):row['old']=l[m.bool()].cpu().tolist()
            groups.append({'index':index,'rows':rows,'advantages':advantages})
        return groups

    def step(self,bank,momentum=False):
        self.guard();torch=self.torch;self.optimizer.zero_grad(set_to_none=True)
        if not momentum:
            for group in bank:
                if group['index'] not in self.splits['training_ids']:
                    raise ValueError('Optimizer updates require training problems')
                if not any(group['advantages']):continue
                for off in range(0,len(group['rows']),2):
                    self.guard();rr=group['rows'][off:off+2]
                    lp,mask=self.logps(self.prompt(group['index']),rr)
                    old=torch.zeros_like(lp)
                    for i,r in enumerate(rr):old[i,mask[i].bool()]=torch.tensor(r['old'],device='cuda')
                    av=group['advantages'][off:off+2]
                    loss=clipped_grpo_loss(lp,old,mask,av,BANK_TASKS*ANSWERS_PER_TASK)
                    loss.backward()
            torch.nn.utils.clip_grad_norm_(self.params,1.)
        self.guard()
        # Explicit zeros preserve Adam's momentum movement on homogeneous banks.
        for p in self.params:
            if p.grad is None:p.grad=torch.zeros_like(p)
        self.optimizer.step();torch.cuda.synchronize();self.updates+=1

    def evaluate(self):
        rows=[]
        for j,index in enumerate(self.splits['test_ids']):
            rows+=self.sample(index,TEST_ANSWERS,TEST_SEED+self.args.seed+j,'test')
        return dict(pass1=sum(r['correct'] for r in rows)/len(rows),responses=len(rows),
                    mean_tokens=sum(r['tokens'] for r in rows)/len(rows),caps=sum(r['censored'] for r in rows))

    def run(self):
        started=time.perf_counter()
        stopped=None
        for bank_index in range(self.planned_banks):
            try:
                bank=self.collect(bank_index)
                for bank_step in range(self.uses):
                    momentum_only=self.args.arm=='momentum' and bank_step>0
                    self.step(bank,momentum=momentum_only)
            except ResourceStop as e:
                stopped=str(e)
                break
        seconds=time.perf_counter()-started
        self.torch.save([p.detach().cpu() for p in self.params],self.out/'adapter.pt')
        self.write('training.json',dict(updates=self.updates,seconds=seconds,stop=stopped,
                    distinct_problems=len(self.seen_problems),fresh_responses=self.fresh_responses,
                    generated_tokens=self.training_tokens))
        if self.updates!=self.planned_banks*self.uses:
            raise ResourceStop('Run stopped before its planned endpoint')
        self.write('test.json',self.evaluate())


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--arm',choices=ARMS,required=True)
    p.add_argument('--name',required=True)
    p.add_argument('--gpu-seconds',type=float,required=True)
    a=p.parse_args()
    if a.gpu_seconds<=0:p.error('Positive whole-run budget required')
    runner=None
    try:runner=Runner(a);runner.run()
    except Exception as e:
        output=ROOT/'workspace/runs'/a.name
        if output.is_dir() and not (output/'failure.json').exists():
            (output/'failure.json').write_text(json.dumps({'type':type(e).__name__,'reason':str(e)},indent=2)+'\n')
        raise
    finally:
        if runner is not None:runner.log.close()


if __name__=='__main__':main()
