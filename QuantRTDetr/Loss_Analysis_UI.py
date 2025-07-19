import inspect
import logging
import os
import sys
import time
import traceback
from datetime import datetime
from random import randint

import torch

from PyQt6 import uic
from PyQt6.QtCore import QObject, pyqtSignal, qInstallMessageHandler, QtMsgType
from PyQt6.QtWidgets import QApplication, QWidget, QLabel, QMessageBox, QDialog, QFileDialog

from QuantRTDetr.mqbench.quant_model import get_to_be_replaced_modules
from QuantRTDetr.plot import generate_error_image, generate_num_image_total, generate_num_image_cmp
from QuantRTDetr.utils.Loss_Analysis import total_loss_analyse, calculate_layer_error,  layer_get, split_list


class Stream(QObject):
    """
    重定向控制台输出到文本框控件
    """
    newText = pyqtSignal(str)

    # 任何定义了类似于文件write方法的对象可以指定给sys.stdout,
    # 所有的标准输出将发送到该方法对象上
    def write(self, text):
        self.newText.emit(str(text))
        QApplication.processEvents()

class QTextEditHandler(logging.Handler):
    def __init__(self, parent):
        super().__init__()
        self.text_edit = parent
        self.formatter = logging.Formatter('%(asctime)s - [%(filename)s][line:%(lineno)d][%(levelname)s]  %(message)s')

    def emit(self, record):
        msg = self.format(record)
        self.text_edit.append(msg)
        QApplication.processEvents()  # 实时显示log内容, 否则将在运行结束后一起显示
        self.text_edit.ensureCursorVisible()

    def format(self, record):
        if record.levelno == logging.DEBUG:
            color = 'gray'
        elif record.levelno == logging.INFO:
            color = 'black'
        elif record.levelno == logging.WARNING:
            color = 'orange'
        elif record.levelno == logging.ERROR:
            color = 'darkRed'
        elif record.levelno == logging.CRITICAL or record.levelno == logging.FATAL:
            color = 'red'
        else:
            color = 'blue'
        new_msg = self.formatter.format(record)
        msg = '<span style="color:{}">{}</span>'.format(color, new_msg)
        return msg


class subWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setGeometry(600,400,275,325)
        self.init_ui()

    def init_ui(self):
        self.setWindowTitle('最终结果')
        self.label = QLabel("正在计算...Please waiting...\n\n\n\nTotal_mse = \n\nTotal_conv_mse = \n\nTotal_linear_mse = \n\n\n\nTotal_snr = \n\nTotal_conv_snr = \n\nTotal_linear_snr = ",self)
        self.label.setGeometry(0,0,275,325)


class MainWindow(QDialog):

    def __init__(self):
        super().__init__()
        self.init_ui()
    def init_ui(self):
        self.ui=uic.loadUi("./UI.ui")
        self.ui.closeEvent=self.closeEvent
        self.ui.setGeometry(450,300,650,550)

        self.total_num=self.ui.total_num
        self.cmp_num=self.ui.cmp_num
        self.total_loss=self.ui.total_loss
        self.cmp_layer=self.ui.cmp_layer
        self.textEdit=self.ui.textEdit

        self.ui.pushButton.clicked.connect(self.display)
        self.ui.pushButton_1.clicked.connect(self.renew_path_1)
        self.ui.pushButton_2.clicked.connect(self.renew_path_2)
        self.ui.pushButton_3.clicked.connect(self.renew_path_3)
        self.ui.pushButton_4.clicked.connect(self.renew_path_4)
        self.ui.pushButton_5.clicked.connect(self.renew_path_5)

        # self.fp_model = torch.load('utils/analyse/fpmodel.pth', weights_only=False)
        # self.fp_modules = get_to_be_replaced_modules(self.fp_model)
        # self.fp_inps = torch.load('utils/analyse/fpmodel_inputs.pth')
        # self.fp_oups = torch.load('utils/analyse/fpmodel_outputs.pth')
        # self.q_inps = torch.load('utils/analyse/qmodel_AdaRound_inputs.pth')
        # self.q_oups = torch.load('utils/analyse/qmodel_AdaRound_outputs.pth')

        # 自定义输出流
        sys.stdout = Stream()
        sys.stdout.newText.connect(self.onUpdateText)

        # Log打印
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.DEBUG)
        formatter = logging.Formatter('%(asctime)s - [%(filename)s][line:%(lineno)d][%(levelname)s]  %(message)s')
        # QTextEdit-Handler
        handler = QTextEditHandler(self.textEdit)
        handler.setFormatter(formatter)
        self.logger.addHandler(handler)
        # File-Handler
        log_file_name = os.path.join(os.path.dirname(__file__), 'Log_Folder', 'log_{time}_{randomn}'.format(
            time=datetime.now().strftime('%Y_%m%d_%H%M%S'), randomn=randint(0, 9)))
        os.makedirs(os.path.dirname(log_file_name), exist_ok=True)
        file_handler = logging.FileHandler(log_file_name)
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)

        # QT 消息处理
        qInstallMessageHandler(self.redirection_msg)

        print('欢迎使用神经网络量化分析工具！')
        print('请先导入文件，切勿手动输入路径！')


    def renew_path_1(self):
        path=QFileDialog.getOpenFileName(self, 'Open file', './', 'pth files(*.pth)')[0]
        try:
            self.fp_model = torch.load(path, weights_only=False)
            self.fp_modules = get_to_be_replaced_modules(self.fp_model)
            self.ui.lineEdit.setText(path)
        except:
            print('文件导入失败，请重新选择文件！')

    def renew_path_2(self):
        path=QFileDialog.getOpenFileName(self, 'Open file', './', 'pth files(*.pth)')[0]
        try:
            self.fp_inps = torch.load(path)
            self.ui.lineEdit_2.setText(path)
        except:
            print('文件导入失败，请重新选择文件！')

    def renew_path_3(self):
        path=QFileDialog.getOpenFileName(self, 'Open file', './', 'pth files(*.pth)')[0]
        try:
            self.fp_oups = torch.load(path)
            self.ui.lineEdit_3.setText(path)
        except:
            print('文件导入失败，请重新选择文件！')

    def renew_path_4(self):
        path=QFileDialog.getOpenFileName(self, 'Open file', './', 'pth files(*.pth)')[0]
        try:
            self.q_inps = torch.load(path)
            self.ui.lineEdit_4.setText(path)
        except:
            print('文件导入失败，请重新选择文件！')

    def renew_path_5(self):
        path=QFileDialog.getOpenFileName(self, 'Open file', './', 'pth files(*.pth)')[0]
        try:
            self.q_oups = torch.load(path)
            self.ui.lineEdit_5.setText(path)
        except:
            print('文件导入失败，请重新选择文件！')

    def display(self):
        if self.ui.lineEdit.text() == '' or self.ui.lineEdit_2.text() == '' or self.ui.lineEdit_3.text() == '' or self.ui.lineEdit_4.text() == '' or self.ui.lineEdit_5.text() == '':
            print('请先选择文件！')
            return
        self.ui.pushButton.clicked.disconnect(self.display)
        if self.total_num.isChecked():
            self.generate_num_total()
        elif self.cmp_num.isChecked():
            self.generate_num_cmp()
        elif self.total_loss.isChecked():
            self.subwindow = subWindow()
            self.subwindow.show()
            self.total_calculate()
        elif self.cmp_layer.isChecked():
            conv_error_inps_mse,conv_modulename_inps_mse=calculate_layer_error(self.fp_modules,self.fp_inps , self.q_inps,
                                                                       'conv', 'mse')
            conv_error_oups_mse,conv_modulename_oups_mse=calculate_layer_error(self.fp_modules,self.fp_oups , self.q_oups,
                                                                       'conv', 'mse')
            linear_error_inps_mse,linear_modulename_inps_mse=calculate_layer_error(self.fp_modules,self.fp_inps , self.q_inps,
                                                                           'linear', 'mse')
            linear_error_oups_mse,linear_modulename_oups_mse=calculate_layer_error(self.fp_modules,self.fp_oups , self.q_oups,
                                                                           'linear', 'mse')

            conv_error_inps_snr,conv_modulename_inps_snr=calculate_layer_error(self.fp_modules,self.fp_inps , self.q_inps,
                                                                          'conv', 'snr')
            conv_error_oups_snr,conv_modulename_oups_snr=calculate_layer_error(self.fp_modules,self.fp_oups , self.q_oups,
                                                                            'conv', 'snr')
            linear_error_inps_snr,linear_modulename_inps_snr=calculate_layer_error(self.fp_modules,self.fp_inps , self.q_inps,
                                                                            'linear', 'snr')
            linear_error_oups_snr,linear_modulename_oups_snr=calculate_layer_error(self.fp_modules,self.fp_oups , self.q_oups,
                                                                            'linear', 'snr')

            generate_error_image(conv_modulename_inps_mse,conv_error_inps_mse,
                                 conv_modulename_oups_mse,conv_error_oups_mse,
                                 linear_modulename_inps_mse,linear_error_inps_mse,
                                 linear_modulename_oups_mse,linear_error_oups_mse,
                                 conv_modulename_inps_snr,conv_error_inps_snr,
                                 conv_modulename_oups_snr,conv_error_oups_snr,
                                 linear_modulename_inps_snr,linear_error_inps_snr,
                                 linear_modulename_oups_snr,linear_error_oups_snr)
            self.ui.pushButton.clicked.connect(self.display)
        else:
            print('请先选择计算方式！')
            self.ui.pushButton.clicked.connect(self.display)
    def generate_num_total(self):
        fp_modules = self.fp_modules+self.fp_modules
        fp = self.fp_inps + self.fp_oups
        q = self.q_inps + self.q_oups
        generate_num_image_total( fp, q)
        self.ui.pushButton.clicked.connect(self.display)

    def generate_num_cmp(self):
        fp_modules = self.fp_modules+self.fp_modules
        fp = self.fp_inps + self.fp_oups
        q = self.q_inps + self.q_oups
        conv_indices, linear_indices= split_list(fp_modules, fp)
        fp_conv, q_conv = layer_get(conv_indices, fp, q)
        fp_linear, q_linear = layer_get(linear_indices, fp, q)
        generate_num_image_cmp(fp_conv, q_conv, fp_linear, q_linear)
        self.ui.pushButton.clicked.connect(self.display)


    def total_calculate(self):
        time_start = time.time()
        fp_list=self.fp_inps+self.fp_oups
        q_list=self.q_inps+self.q_oups
        fp_modules=self.fp_modules+self.fp_modules
        total_mse,conv_mse,linear_mse=total_loss_analyse(fp_modules, fp_list,q_list, 'mse')
        total_snr,conv_snr,linear_snr=total_loss_analyse(fp_modules, fp_list,q_list, 'snr')
        time_end = time.time()
        self.subwindow.label.setText('计算完成，总耗时：{}s\n\n\n\nTotal_mse = {}\n\nTotal_conv_mse = {}\n\nTotal_linear_mse = {}\n\n\n\nTotal_snr = {}\n\nTotal_conv_snr = {}\n\nTotal_linear_snr = {}'.format(time_end-time_start,total_mse,conv_mse,linear_mse,total_snr,conv_snr,linear_snr))
        self.ui.pushButton.clicked.connect(self.display)


    def closeEvent(self, event):
        """
        重写closeEvent, 程序结束时将stdout恢复默认
        """
        reply = QMessageBox.question(
            self, '提示', '确定要退出吗?',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
        if reply == QMessageBox.StandardButton.Yes:
            sys.stdout = sys.__stdout__
            event.accept()
            res = super().closeEvent(event)
        else:
            event.ignore()
            res = None
        return res


    def onUpdateText(self, text):
        """
        重定向控制台输出到文本框控件
        """
        if text == '\n':
            # print函数默认会在输出内容后自动添加一个换行符\n
            # 后续脚本能够保证，每次显示print内容时，都是从一个新行的行首开始，不再需要这个换行符，跳过即可
            return
        cursor = self.textEdit.textCursor()

        if cursor.position() == cursor.block().position():
            # 如果当前光标位置是行首, 直接打印文字内容
            cursor.insertText(text)
        else:
            # 如果当前光标位置是行中, 换行，从下一行行首开始打印文字内容
            cursor.movePosition(cursor.MoveOperation.End)
            cursor.insertText('\n' + text)
        self.textEdit.setTextCursor(cursor)
        self.textEdit.ensureCursorVisible()
        return

    def redirection_msg(self, mode, context, message):
        """
        打印错误信息并且弹出警告窗口
        """
        frame = inspect.currentframe().f_back
        filename = frame.f_code.co_filename
        lineno = frame.f_lineno
        funcname = frame.f_code.co_name
        if mode == QtMsgType.QtInfoMsg:
            mode = 20
        elif mode == QtMsgType.QtWarningMsg:
            mode = 30
        elif mode == QtMsgType.QtCriticalMsg:
            mode = 50
        elif mode == QtMsgType.QtFatalMsg:
            mode = 50
        else:
            mode = 10

        record = self.logger.makeRecord(name=self.logger.name, level=mode, fn=filename, lno=lineno, msg=message,
                                        args=(), exc_info=None, func=funcname, sinfo=None)
        self.logger.handle(record)


def error_handler(exc_type, exc_value, exc_tb):
    error_message = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
    reply = QMessageBox.critical(
        None, 'Error Caught!:', error_message,
        QMessageBox.StandardButton.Abort | QMessageBox.StandardButton.Retry,
        QMessageBox.StandardButton.Abort)
    if reply == QMessageBox.StandardButton.Abort:
        sys.exit(1)


if __name__=='__main__':
    sys.excepthook = error_handler
    app=QApplication(sys.argv)
    window=MainWindow()
    window.ui.show()
    sys.exit(app.exec())

