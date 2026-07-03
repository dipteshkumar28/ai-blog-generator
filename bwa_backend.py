from __future__ import annotations
from pydantic import BaseModel,Field
import operator
from typing import TypedDict, List, Annotated,Literal,Optional
from langchain_core.messages import SystemMessage,HumanMessage
from langgraph.graph import StateGraph , START, END
from langgraph.types import Send
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.tools.tavily_search import TavilySearchResults 
import streamlit as st
import base64
from dotenv import load_dotenv
from pathlib import Path
import os
from prompts import ROUTER_SYSTEM,RESEARCH_SYSTEM,ORCH_SYSTEM,WORKER_PROMPT,DECIDE_IMAGES_SYSTEM

load_dotenv()

gemini_key = os.getenv("GEMINI_API_KEY") or st.secrets["GEMINI_API_KEY"]
tavily_key = os.getenv("TAVILY_API_KEY") or st.secrets["TAVILY_API_KEY"]

os.environ["GEMINI_API_KEY"] = gemini_key
os.environ["TAVILY_API_KEY"] = tavily_key
llm=ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite",temperature=0,timeout=120)

class Task(BaseModel):
    id:int
    title:str

    goal:str=Field(...,description="One sentence describing what the reader should be able to do/understand after this section.")
 
    bullets:List[str]=Field(
        ...,
        min_length=3,
        max_length=6,
        description="3-6 concrete, non-overlapping subpoints to cover in this section."
    )

    target_words:int=Field(
        ...,
        description="Target word count for this section (120-550)."
    )

    tags:List[str]=Field(default_factory=list)
    requires_research:bool=False
    requires_citations:bool=False
    requires_code:bool=False

class Plan(BaseModel):
    blog_title:str
    audience:str=Field(...,description="Who this blog is for.")
    tone:str=Field(...,description="Writing tone (e.g., practical, crisp).")
    blog_kind:Literal["explainer","tutorial","news_roundup","comparision","system_design"]="explainer"
    constraints:List[str]=Field(default_factory=list)
    tasks:List[Task]

class EvidenceItem(BaseModel):
    title:str
    url:str
    published_at:Optional[str]=None # keep if Tavily provides; DO NOT rely on it
    snippet:Optional[str]=None
    source:Optional[str]=None

class RouterDecision(BaseModel):
    needs_research:bool
    mode:Literal["closed_book","hybrid","open_book"]
    queries:List[str]=Field(default_factory=list)

class EvidencePack(BaseModel):
    evidence:List[EvidenceItem]=Field(default_factory=list)

class ImageSpec(BaseModel):
    placeholder:str=Field(...,description="e.g. [[IMAGE_1]]")
    filename:str=Field(...,description="Save under images/, e.g. qkv_flow.png")
    alt:str
    caption:str
    prompt:str=Field(...,description="Prompt to send to image generation model")
    size:Literal["1024x1024","1024x1536","1536x1024"]="1024x1024"
    quality:Literal["low","medium","high"]="medium"

class GlobalImagePlan(BaseModel):
    md_with_placeholders:str
    images:List[ImageSpec]=Field(default_factory=list)


class State(TypedDict):
    topic:str
    mode:str
    needs_research:bool
    queries:List[str]
    evidence:List[EvidenceItem]
    plan:Optional[Plan]
    # reducer: results from workers get concatenated automatically
    sections:Annotated[List[tuple[int,str]],operator.add]
    merged_md:str
    md_with_placeholders:str
    image_specs:List[dict]
    final:str


def router_node(state:State)->dict:
    topic=state["topic"]
    decider=llm.with_structured_output(RouterDecision)
    decision=decider.invoke(
        [
            SystemMessage(content=ROUTER_SYSTEM),
            HumanMessage(content=f"Topic: {topic}")
        ]
    )

    return {
        "needs_research":decision.needs_research,
        "mode":decision.mode,
        "queries":decision.queries
    }

def route_next(state:State)->str:
    return "research" if state["needs_research"] else "orchestrator"
    
def _tavily_search(query:str,max_results:int=5) -> List[dict]:
    tool=TavilySearchResults(max_results=max_results)
    results=tool.invoke({"query":query})

    normalized:List[dict]=[]

    for r in results or []:
        normalized.append(
            {
                "title": r.get("title") or "",
                "url": r.get("url") or "",
                "snippet": r.get("content") or r.get("snippet") or "",
                "published_at": r.get("published_date") or r.get("published_at"),
                "source": r.get("source"),
            }
        )

    return normalized



def research_node(state:State) -> dict:
     queries=(state.get("queries",[])) or []
     max_results=6

     raw_results:list[dict]=[]

     for q in queries:
         raw_results.extend(_tavily_search(q,max_results=max_results))

     if not raw_results:
         return {"evidence":[]}
     
     extractor=llm.with_structured_output(EvidencePack)

     pack=extractor.invoke(
         [
             SystemMessage(content=RESEARCH_SYSTEM),
             HumanMessage(content=f"Raw results:\n{raw_results}")
         ]
     )

     # Deduplicate by url
     dedup={}
     for e in pack.evidence:
         if e.url:
             dedup[e.url]=e

     return {"evidence":list(dedup.values())}



def orchestrator(state:State)-> dict:
    evidence=state.get("evidence",[])
    mode=state.get("mode","closed_book")
    plan=llm.with_structured_output(Plan).invoke(
        [
            SystemMessage(
                content=(
                   ORCH_SYSTEM
                )
            ),
            HumanMessage(content=
                         f"Topic: {state['topic']}\n"
                         f"Mode: {mode}\n\n"
                         f"Evidence (ONLY use for fresh claims; may be empty):\n"
                         f"{[e.model_dump() for e in evidence][:16]}"
                         
                        )
        ]
    )
    return {'plan':plan}


def fanout(state: State):
    return [
        Send(
            "worker",
            {
                "task_index": idx,      
                "task": task.model_dump(),         
                "topic": state["topic"],
                "mode": state["mode"],
                "plan": state["plan"].model_dump(),
                "evidence": [e.model_dump() for e in state.get("evidence", [])],
            },
        )
        for idx, task in enumerate(state["plan"].tasks)
    ]

def worker(payload: dict) -> dict:
    task_index = payload["task_index"] 
    task_data = payload["task"]
    if isinstance(task_data, Task):
        task = task_data
    else:
        task = Task(**task_data)

    # Safely extract Plan
    plan_data = payload["plan"]
    if isinstance(plan_data, Plan):
        plan = plan_data
    else:
        plan = Plan(**plan_data)

    # Safely extract Evidence items
    evidence = []
    for e in payload.get("evidence", []):
        if isinstance(e, EvidenceItem):
            evidence.append(e)
        else:
            evidence.append(EvidenceItem(**e))

    topic = payload["topic"]
    
    mode = payload.get("mode", "closed_book")
    bullets_text = "\n- " + "\n- ".join(task.bullets)

    evidence_text = ""
    if evidence:
        evidence_text = "\n".join(
            f"- {e.title} | {e.url} | {e.published_at or 'date:unknown'}".strip()
            for e in evidence[:20]
        )

    response = llm.invoke(
        [
            SystemMessage(content=WORKER_PROMPT),
            HumanMessage(
                content=(
                    f"Blog title: {plan.blog_title}\n"
                    f"Audience: {plan.audience}\n"
                    f"Tone: {plan.tone}\n"
                    f"Blog kind: {plan.blog_kind}\n"
                    f"Constraints: {plan.constraints}\n"
                    f"Topic: {topic}\n"
                    f"Mode: {mode}\n\n"
                    f"Section title: {task.title}\n"
                    f"Goal: {task.goal}\n"
                    f"Target words: {task.target_words}\n"
                    f"Tags: {task.tags}\n"
                    f"requires_research: {task.requires_research}\n"
                    f"requires_citations: {task.requires_citations}\n"
                    f"requires_code: {task.requires_code}\n"
                    f"Bullets:{bullets_text}\n\n"
                    f"Evidence (ONLY use these URLs when citing):\n{evidence_text}\n"
                )
            )
        ]
    )

    raw = response.content
    if isinstance(raw, list) and raw and isinstance(raw[0], dict):
        section_md = raw[0].get("text", "").strip()
    else:
        section_md = str(raw).strip()

    return {"sections": [(task_index, section_md)]}


# ============================================================
# 8) ReducerWithImages (subgraph)
#    merge_content -> decide_images -> generate_and_place_images
# ============================================================
def merge_content(state:State)->dict:
    plan=state["plan"]

    ordered_sections=[md for _, md in sorted(state["sections"], key=lambda x: x[0])]
    body="\n\n".join(ordered_sections).strip()
    merged_md=f"# {plan.blog_title}\n\n{body}\n"
    return {"merged_md":merged_md}



def decide_images(state:State)->dict:
    planner=llm.with_structured_output(GlobalImagePlan)
    merged_md=state["merged_md"]
    plan=state["plan"]
    assert plan is not None, "Plan must be present in state for image decision."

    image_plan=planner.invoke(
         [
             SystemMessage(content=DECIDE_IMAGES_SYSTEM),
             HumanMessage(
                 content=(
                     f"Blog kind: {plan.blog_kind}\n"
                     f"Topic: {state['topic']}\n\n"
                     "Insert placeholders + propose image prompts.\n\n"
                     f"{merged_md}"
                 )
             )
         ]

    )

    return {
        "md_with_placeholders":image_plan.md_with_placeholders,
        "image_specs":[img.model_dump() for img in image_plan.images]
    }

def _gemini_generate_image_bytes(prompt:str)->bytes:
    """
    Returns raw image bytes generated by Gemini.
    """
    api_key = os.getenv("GEMINI_API_KEY_FOR_IMAGE") or st.secrets["GEMINI_API_KEY_FOR_IMAGE"]
    if not api_key:
        raise ValueError("GEMINI_API_KEY_FOR_IMAGE is not set in environment variables.")

    llm_for_image=ChatGoogleGenerativeAI(
        model="gemini-3.1-flash-image",
        google_api_key=api_key, temperature=0)

    response=llm_for_image.invoke(
        prompt,
        generation_config={
            "response_modalities":["TEXT", "IMAGE"]
        }

    )
     # Search for generated image
    if isinstance(response.content, list):
        for part in response.content:

            # Newer LangChain versions
            if isinstance(part, dict):
                image_url = part.get("image_url")

                if image_url:
                    b64 = image_url["url"].split(",")[-1]
                    return base64.b64decode(b64)

                inline = part.get("inline_data")
                if inline:
                    return base64.b64decode(inline["data"])

    raise RuntimeError("No image returned.")


def generate_and_place_images(state:State)->dict:
    plan=state["plan"]
    if plan is None:
      raise ValueError("Plan must be present in state.")
    
    md=state.get("md_with_placeholders") or state["merged_md"]
    images_specs=state.get("image_specs",[]) or []

    if not images_specs:
        filename="blog.md"
        Path(filename).write_text(md, encoding="utf-8")
        return {"final":md}
     
    image_dir=Path("images")
    image_dir.mkdir(exist_ok=True)

    for spec in images_specs:
        placeholder = spec.get("placeholder")
        filename = spec.get("filename")
        out_path=image_dir/filename

        # generate only if needed
        if not out_path.exists():
            try:
                img_bytes=_gemini_generate_image_bytes(spec["prompt"])
                out_path.write_bytes(img_bytes)
            except Exception as e:
                # graceful fallback: keep doc usable
                prompt_block = (
                    f"> **[IMAGE GENERATION FAILED]** {spec.get('caption','')}\n>\n"
                    f"> **Alt:** {spec.get('alt','')}\n>\n"
                    f"> **Prompt:** {spec.get('prompt','')}\n>\n"
                    f"> **Error:** {e}\n"
                )
                md = md.replace(placeholder, prompt_block)
                continue
        
        img_md= f"![{spec['alt']}](images/{filename})\n*{spec['caption']}*"
        md=md.replace(placeholder,img_md)
    
    filename="blog.md"
    Path(filename).write_text(md, encoding="utf-8")
    return {"final":md}


def reducer_node(state: State) -> dict:

    plan = state["plan"]

    ordered_sections = [md for _, md in sorted(state["sections"], key=lambda x: x[0])]
    body = "\n\n".join(ordered_sections).strip()
    final_md = f"# {plan.blog_title}\n\n{body}\n"

    filename = "blog.md"
    Path(filename).write_text(final_md, encoding="utf-8")

    return {"final": final_md}


# build reducer subgraph
reducer_graph = StateGraph(State)
reducer_graph.add_node("merge_content", merge_content)
reducer_graph.add_node("decide_images", decide_images)
reducer_graph.add_node("generate_and_place_images", generate_and_place_images)
reducer_graph.add_edge(START, "merge_content")
reducer_graph.add_edge("merge_content", "decide_images")
reducer_graph.add_edge("decide_images", "generate_and_place_images")
reducer_graph.add_edge("generate_and_place_images", END)
reducer_subgraph = reducer_graph.compile()




g = StateGraph(State)
g.add_node("router", router_node)
g.add_node("research", research_node)
g.add_node("orchestrator", orchestrator)
g.add_node("worker", worker)
g.add_node("reducer", reducer_subgraph)

g.add_edge(START, "router")
g.add_conditional_edges("router", route_next, {"research": "research", "orchestrator": "orchestrator"})
g.add_edge("research", "orchestrator")

g.add_conditional_edges("orchestrator", fanout, ["worker"])
g.add_edge("worker", "reducer")
g.add_edge("reducer", END)

app = g.compile()
app