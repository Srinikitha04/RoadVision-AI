from step69_utils import calculate_iou

def matched_ids(baseline,current):
    pairs=[]
    for i,a in enumerate(baseline):
        for j,b in enumerate(current):
            if a["class_id"]==b["class_id"]:
                score=calculate_iou(a["box"],b["box"])
                if score>=0.5:
                    pairs.append((score,i,j))
    used_a=set()
    used_b=set()
    for score,i,j in sorted(pairs,reverse=True):
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
    return used_a
