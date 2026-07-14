import rclpy                                # ROS 2 Pythonクライアントライブラリ
from rclpy.node import Node                 # ノードクラスをインポート
from sobits_interfaces.srv import ModeCtrl  # ModeCtrlサービスインターフェースをインポート
import time                                 # timeモジュールをインポート

# MinimalServiceクラスを定義し、Nodeクラスを継承
class MinimalService(Node):
   def __init__(self):
       # 親クラスのコンストラクタを呼び出し、ノード名を'minimal_service'に設定
       super().__init__('minimal_service')
       # 'mode_ctrl'という名前でModeCtrlサービスを作成し、コールバック関数を設定
       self.srv = self.create_service(ModeCtrl, 'mode_ctrl', self.mode_ctrl_callback)
       # サービスが利用可能になるまで待機
       self.get_logger().info('Waiting for service...')

   # サービスリクエストを処理するコールバック関数
   def mode_ctrl_callback(self, request, response):       
       # リクエストのモードが1の場合、responseにTrueを設定
       time.sleep(5)                      # 5秒間の遅延を追加
       if request.mode == 1:
           response.response = True
           self.get_logger().info('select mode 1')           
       # それ以外の場合、responseにFalseを設定
       else:
           response.response = False
           self.get_logger().info('select other mode')   
       # レスポンスを返す
       return response

# メイン関数
def main(args=None):
   # rclpyライブラリを初期化
   rclpy.init(args=args)
   # MinimalServiceノードのインスタンスを作成
   minimal_service = MinimalService()
   # ノードが終了するまでスピン（実行）し続ける
   rclpy.spin(minimal_service)
   # rclpyライブラリをシャットダウン
   rclpy.shutdown()

# スクリプトが直接実行された場合にmain関数を呼び出す
if __name__ == '__main__':
   main()