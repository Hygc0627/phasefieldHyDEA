"""
Taken from: https://github.com/vc-bonn/Spline_PINN
"""
import os
import torch
import datetime as dt
from torch.utils.tensorboard import SummaryWriter
from natsort import natsorted


class Logger():
	
	def __init__(self,name,datetime=None,use_csv=True,use_tensorboard=False):
		"""
		Logger logs metrics to CSV files / tensorboard
		:name: logging name (e.g. model name / dataset name / ...)
		:datetime: date and time of logging start (useful in case of multiple runs). Default: current date and time is picked
		:use_csv: log output to csv files (needed for plotting)
		:use_tensorboard: log output to tensorboard
		"""
		self.name = name
		if datetime:
			self.datetime=datetime
		else:
			self.datetime = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
		
		self.use_csv = use_csv
		if use_csv:
			os.makedirs('Logger/{}/{}/logs'.format(name,self.datetime),exist_ok=True)
			os.makedirs('Logger/{}/{}/plots'.format(name,self.datetime),exist_ok=True)
		
		self.use_tensorboard = use_tensorboard
		if use_tensorboard:
			directory = 'Logger/tensorboard/{} {}'.format(name,self.datetime)
			os.makedirs(directory,exist_ok=True)
			self.writer = SummaryWriter(directory)
	
	
	def log(self,item,value,index):
		"""
		log index value couple for specific item into csv file / tensorboard
		:item: string describing item (e.g. "training_loss","test_loss")
		:value: value to log
		:index: index (e.g. batchindex / epoch)
		"""
		
		if self.use_csv:
			filename = 'Logger/{}/{}/logs/{}.log'.format(self.name,self.datetime,item)
			
			if os.path.exists(filename):
				append_write = 'a'
			else:
				append_write = 'w'
			
			with open(filename, append_write) as log_file:
				log_file.write("{}, {}\n".format(index,value))    #“写入”数据
		
		if self.use_tensorboard:
			self.writer.add_scalar(item,value,index)
	
	def save_state(self,model,optimizer,index="final"):
		"""
		saves state of model and optimizer
		:model: model to save (if list: save multiple models)
		:optimizer: optimizer (if list: save multiple optimizers)
		:index: index of state to save (e.g. specific epoch)
		"""
		os.makedirs('Logger/{}/{}/states'.format(self.name,self.datetime),exist_ok=True)
		path = 'Logger/{}/{}/states/{}.state'.format(self.name,self.datetime,index)
		state = {}

		if type(model) is not list:
			model = [model]
		for i,m in enumerate(model):
			state.update({'model{}'.format(i):m.state_dict()})
		
		if type(optimizer) is not list:
			optimizer = [optimizer]
		for i,o in enumerate(optimizer):
			state.update({'optimizer{}'.format(i):o.state_dict()})
		
		torch.save(state, path)
	

	def load_state(self,model,optimizer,datetime=None,index=None,continue_datetime=False):
		"""
		loads state of model and optimizer
		:model: model to load (if list: load multiple models)
		:optimizer: optimizer to load (if list: load multiple optimizers; if None: don't load)
		:datetime: date and time from run to load (if None: take latest folder)
		:index: index of state to load (e.g. specific epoch) (if None: take latest index)
		:continue_datetime: flag whether to continue on this run. Default: False
		:return: datetime, index (helpful, if datetime / index wasn't given)
		"""

		if datetime is None:

			for _,dirs,_ in os.walk('Logger/{}/'.format(self.name)):
				datetime = sorted(dirs)[-1]
				if datetime == self.datetime:
					datetime = sorted(dirs)[-2]
				break

		if index is None:
			for _,_,files in os.walk('Logger/{}/{}/states/'.format(self.name,datetime)):
				index = os.path.splitext(natsorted(files)[-1])[0]
				break
		
		path = 'Logger/{}/{}/states/{}.state'.format(self.name,datetime,index)
		state = torch.load(path)
		
		if type(model) is not list:
			model = [model]
		for i,m in enumerate(model):
			m.load_state_dict(state['model{}'.format(i)])
		
		if optimizer is not None:
			if type(optimizer)is not list:
				optimizer = [optimizer]
			for i,o in enumerate(optimizer):
				o.load_state_dict(state['optimizer{}'.format(i)])
		
		return datetime, index

