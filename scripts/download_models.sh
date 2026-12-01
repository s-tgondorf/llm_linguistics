for rev in step8000 step12000 step16000 step20000 step24000 step28000 step32000 step36000 step40000
do
    hf download allenai/Olmo-3-7B-Think-SFT\
        --revision "$rev" 
done