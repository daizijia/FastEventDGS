CUDA_VISIBLE_DEVICES='1' nohup python -u train.py -s ../dataset/FastEventDGS/BlenderDynamicEvent/butterfly -m output/butterfly --eval --iterations 30000 --config config/syn.yml > output.txt 2>&1 &

CUDA_VISIBLE_DEVICES='1' nohup python -u train.py -s ../dataset/FastEventDGS/Gen4Dynamic/napkin -m output/napkin --eval --iterations 30000 --config config/realworld.yml > output1.txt 2>&1 &